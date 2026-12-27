"""Stage 8A (Cap: $2.80, expected ~$1.50-$1.90 H100): Expand DROID (`45` MP4s -> `~4.0M` real `15 fps` frames,
`~14,000` episodes) with EXACT frame-aligned 8-DoF `observation.state` & `action` extraction!

Pre-registered in `PREREG_STAGE8_PHASE2_ACTION_COND_AND_MULTISEED.md` Section 1:
  - Reads `meta/episodes/chunk-000/file-000.parquet` (`45` MP4 files `file-000..044`, `13` data parquets
    `data/chunk-000/file-000..012.parquet`) from `lerobot/droid_1.0.1`.
  - Uses exact LeRobot v3.0 timestamp slicing `start_f = int(round(from_timestamp * 15.0))`, strictly skipping
    any file-boundary rollover episodes (`start_f < 0` or `start_f + el > n_decoded`).
  - Packs ONLY valid aligned episodes contiguously into `/vol/droid_vq8x8_4m_act_v1/`:
      - `tokens_i16.pt`:  `(N_frames, 64)` int16 (`amused-256` 8x8 VQ codes, V=8,192)
      - `states_f16.pt`:  `(N_frames, 8)`  float16 (`observation.state`: 7 joint rad + 1 gripper)
      - `actions_f16.pt`: `(N_frames, 8)`  float16 (`action`: 8-DoF absolute target pose)
      - `index.json` + `stage8a_diag.json`
  - Mandatory Gate 8A Verification: computes per-MP4 `Pearson_r(||state[t+1] - state[t]||_2, pixel_L1[t])`
    (verifying exact 0-frame misalignment across ALL 45 MP4s, requiring mean `r > 0.25`!) + preserves identical
    `sha256(str(ep_idx)) % 100 >= 85` (`15%`) val split so zero episodes ever leak across train/val.

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage8a_droid_expand.py
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage8a-droid-4m-act"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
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
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _ep_is_val(ep_idx: int) -> bool:
    h = int(hashlib.sha256(str(int(ep_idx)).encode()).hexdigest()[:8], 16)
    return (h % 100) >= 85


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage8a_expand_and_align(
    max_mp4_files: int = 45,
    encode_bs: int = 512,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    import av
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_path = out_dir / "stage8a_diag.json"
    if (not force_recompute) and diag_path.exists() and (out_dir / "tokens_i16.pt").exists() and (out_dir / "states_f16.pt").exists():
        d = json.loads(diag_path.read_text())
        if d.get("GATE_8A_PASS"):
            print(f"[Stage 8A] Reusing verified cached 4M corpus at {out_dir}", flush=True)
            return d

    print("[Stage 8A] Loading amused/amused-256 VQModel (bfloat16)...", flush=True)
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()

    print("[Stage 8A] Downloading episode metadata parquet...", flush=True)
    ep_pq = hf_hub_download("lerobot/droid_1.0.1", "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")
    tbl = pq.read_table(ep_pq)

    vkey = "observation.images.exterior_1_left"
    ep_idx_col = tbl["episode_index"].to_pylist()
    ep_len_col = tbl["length"].to_pylist()
    d_chunk_col = tbl["data/chunk_index"].to_pylist()
    d_file_col = tbl["data/file_index"].to_pylist()
    v_chunk_col = tbl[f"videos/{vkey}/chunk_index"].to_pylist()
    v_file_col = tbl[f"videos/{vkey}/file_index"].to_pylist()
    v_from_col = tbl[f"videos/{vkey}/from_timestamp"].to_pylist()
    v_to_col = tbl[f"videos/{vkey}/to_timestamp"].to_pylist()

    by_file: Dict[int, List[Tuple[int, int, float, float]]] = {}
    needed_data_files = set()
    for ei, el, dc, df, vc, vf, ft, tt in zip(
        ep_idx_col, ep_len_col, d_chunk_col, d_file_col, v_chunk_col, v_file_col, v_from_col, v_to_col
    ):
        if int(vc) == 0 and int(vf) < max_mp4_files:
            by_file.setdefault(int(vf), []).append((int(ei), int(el), float(ft), float(tt)))
            needed_data_files.add((int(dc), int(df)))
    for fi in by_file:
        by_file[fi].sort(key=lambda r: r[2])

    print(
        f"[Stage 8A] Target MP4s={len(by_file)} (0..{max(by_file)}), total meta eps={sum(len(v) for v in by_file.values()):,}, "
        f"data parquets needed={len(needed_data_files)}",
        flush=True,
    )

    # 1) Download and index ONLY required columns (`episode_index`, `frame_index`, `observation.state`, `action`) from data parquets
    ep_state_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    t_pq0 = time.time()
    for dc, df in sorted(needed_data_files):
        dp = hf_hub_download("lerobot/droid_1.0.1", f"data/chunk-{dc:03d}/file-{df:03d}.parquet", repo_type="dataset")
        dt = pq.read_table(dp, columns=["episode_index", "frame_index", "observation.state", "action"])
        e_arr = dt["episode_index"].to_numpy(zero_copy_only=False)
        f_arr = dt["frame_index"].to_numpy(zero_copy_only=False)
        # Convert fixed-size list columns cleanly to 2D float32 arrays
        s_mat = np.stack(dt["observation.state"].to_pylist(), axis=0).astype(np.float32)  # (N, 8)
        a_mat = np.stack(dt["action"].to_pylist(), axis=0).astype(np.float32)             # (N, 8)
        # Group contiguous episode slices
        boundaries = np.flatnonzero(np.diff(e_arr) != 0) + 1
        starts = np.concatenate([[0], boundaries])
        ends = np.concatenate([boundaries, [len(e_arr)]])
        for st_i, en_i in zip(starts, ends):
            ei_v = int(e_arr[st_i])
            f_sub = f_arr[st_i:en_i]
            # Verify monotonic 0..L-1 frame_index (or sort if ever out of order)
            if len(f_sub) > 1 and not np.all(np.diff(f_sub) == 1):
                order = np.argsort(f_sub)
                ep_state_map[ei_v] = (s_mat[st_i:en_i][order], a_mat[st_i:en_i][order])
            else:
                ep_state_map[ei_v] = (s_mat[st_i:en_i], a_mat[st_i:en_i])
        del dt, s_mat, a_mat
    print(f"[Stage 8A] Indexed {len(ep_state_map):,} episode state/action arrays in {time.time()-t_pq0:.1f}s.", flush=True)

    # 2) Verify VQ input range ([-1, 1] vs [0, 1]) identically to Stage 3A on file-000
    tmp_mp4_dir = Path("/tmp/droid_mp4_cache")
    tmp_mp4_dir.mkdir(parents=True, exist_ok=True)

    def _dl_mp4(fi: int) -> str:
        # Download raw MP4s to container-local /tmp so vol.commit() never syncs ~12 GB of temporary video blobs!
        return hf_hub_download(
            "lerobot/droid_1.0.1",
            f"videos/{vkey}/chunk-000/file-{fi:03d}.mp4",
            repo_type="dataset",
            cache_dir=str(tmp_mp4_dir),
        )

    file_indices = sorted(by_file.keys())
    mp4_0 = _dl_mp4(file_indices[0])
    c0 = av.open(mp4_0)
    first_img = next(c0.decode(c0.streams.video[0])).to_ndarray(format="rgb24")
    c0.close()
    with torch.no_grad():
        ti = torch.from_numpy(first_img).unsqueeze(0).permute(0, 3, 1, 2).to(device, torch.bfloat16) / 255.0
        ti = F.interpolate(ti, size=(128, 128), mode="bilinear", align_corners=False)
        r_m11 = ((vq(ti * 2.0 - 1.0).sample.float().clamp(-1, 1) + 1.0) * 0.5)
        r_01 = vq(ti).sample.float().clamp(0, 1)
        tf32 = ti.float()
        psnr_m11 = float(-10.0 * np.log10(max(float((r_m11 - tf32).pow(2).mean().item()), 1e-8)))
        psnr_01 = float(-10.0 * np.log10(max(float((r_01 - tf32).pow(2).mean().item()), 1e-8)))
        use_m11 = psnr_m11 > psnr_01
        vq_psnr_info = {"psnr_m11_db": round(psnr_m11, 2), "psnr_01_db": round(psnr_01, 2), "selected_range": "[-1,1]" if use_m11 else "[0,1]"}
        print(f"[Stage 8A] VQ input range check: {vq_psnr_info}", flush=True)
        assert max(psnr_m11, psnr_01) > 18.0

    @torch.no_grad()
    def _encode_chunk_and_l1(arr: np.ndarray, prev_last_f: Optional[torch.Tensor]) -> Tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        """Encode `(N, H, W, 3)` uint8 -> `(N, 64)` int16 VQ codes AND exact frame-to-frame pixel L1 `(N,)`."""
        x = torch.from_numpy(arr).to(device=device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
        x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        # Pixel L1 diff vs previous frame on [0, 1] 128x128 RGB
        xf = x.float()
        if prev_last_f is None:
            l1_0 = torch.zeros((1,), device=device, dtype=torch.float32)
        else:
            l1_0 = (xf[0:1] - prev_last_f).abs().mean(dim=(1, 2, 3))
        if xf.shape[0] > 1:
            l1_rest = (xf[1:] - xf[:-1]).abs().mean(dim=(1, 2, 3))
            l1_all = torch.cat([l1_0, l1_rest], dim=0)
        else:
            l1_all = l1_0
        next_prev = xf[-1:].detach()

        x_in = (x * 2.0 - 1.0) if use_m11 else x
        lat = vq.encode(x_in).latents
        _, _, (_, _, indices) = vq.quantize(lat)
        return indices.reshape(arr.shape[0], 64).to(torch.int16).cpu(), l1_all.cpu().numpy(), next_prev

    # 3) Prefetch MP4s in background thread pool while GPU streams decoding + VQ encoding!
    dl_pool = cf.ThreadPoolExecutor(max_workers=4)
    dl_futs = {fi: dl_pool.submit(_dl_mp4, fi) for fi in file_indices[:6]}
    next_prefetch_idx = 6

    kept_toks: List[torch.Tensor] = []
    kept_states: List[torch.Tensor] = []
    kept_actions: List[torch.Tensor] = []
    episodes_meta: List[Dict[str, Any]] = []
    per_mp4_corr: List[Dict[str, Any]] = []
    global_off = 0
    skipped_boundary = 0
    skipped_missing_state = 0

    for list_pos, fi in enumerate(file_indices):
        # Submit next prefetch
        while next_prefetch_idx < len(file_indices) and len(dl_futs) < 6:
            nfi = file_indices[next_prefetch_idx]
            dl_futs[nfi] = dl_pool.submit(_dl_mp4, nfi)
            next_prefetch_idx += 1
        mp4_path = dl_futs.pop(fi).result()

        q_batches: "queue.Queue[Any]" = queue.Queue(maxsize=4)
        dec_err: List[BaseException] = []
        dec_count = [0]

        def _producer(mp4_f: str) -> None:
            try:
                cont = av.open(mp4_f)
                st = cont.streams.video[0]
                st.thread_type = "AUTO"
                st.thread_count = 8
                buf_f: List[np.ndarray] = []
                for fr in cont.decode(st):
                    buf_f.append(fr.to_ndarray(format="rgb24"))
                    dec_count[0] += 1
                    if len(buf_f) >= encode_bs:
                        q_batches.put(np.stack(buf_f, axis=0))
                        buf_f.clear()
                if buf_f:
                    q_batches.put(np.stack(buf_f, axis=0))
                    buf_f.clear()
                cont.close()
            except BaseException as exc:
                dec_err.append(exc)
            finally:
                q_batches.put(None)

        th = threading.Thread(target=_producer, args=(mp4_path,), daemon=True)
        th.start()
        f_toks: List[torch.Tensor] = []
        f_l1s: List[np.ndarray] = []
        prev_f_t: Optional[torch.Tensor] = None
        while True:
            item = q_batches.get()
            if item is None:
                break
            tk, l1_c, prev_f_t = _encode_chunk_and_l1(item, prev_f_t)
            f_toks.append(tk)
            f_l1s.append(l1_c)
        th.join()
        if dec_err:
            raise dec_err[0]

        file_tok = torch.cat(f_toks, dim=0)  # (N_dec, 64) int16
        file_l1 = np.concatenate(f_l1s, axis=0)  # (N_dec,) float32
        n_dec = int(file_tok.shape[0])

        dq_all: List[np.ndarray] = []
        l1_all: List[np.ndarray] = []
        file_kept_eps = 0
        for ei, el, ft, tt in by_file[fi]:
            start_f = int(round(ft * 15.0))
            end_f = start_f + el
            if start_f < 0 or end_f > n_dec:
                skipped_boundary += 1
                continue
            if el < 24:
                continue
            sa = ep_state_map.get(ei)
            if sa is None or sa[0].shape[0] != el:
                skipped_missing_state += 1
                continue
            s_arr, a_arr = sa
            # Collect per-frame ||delta q||_2 vs pixel L1 for exact 0-frame alignment verification!
            if el >= 10:
                dq = np.linalg.norm(s_arr[1:] - s_arr[:-1], axis=-1)
                pl1 = file_l1[start_f + 1 : end_f]
                dq_all.append(dq)
                l1_all.append(pl1)

            kept_toks.append(file_tok[start_f:end_f].clone())
            kept_states.append(torch.from_numpy(s_arr).to(torch.float16))
            kept_actions.append(torch.from_numpy(a_arr).to(torch.float16))
            episodes_meta.append(
                {
                    "episode_index": ei,
                    "offset": global_off,
                    "length": el,
                    "is_val": _ep_is_val(ei),
                    "file_index": fi,
                }
            )
            global_off += el
            file_kept_eps += 1

        if dq_all:
            dq_cat = np.concatenate(dq_all)
            l1_cat = np.concatenate(l1_all)
            r_val = float(np.corrcoef(dq_cat, l1_cat)[0, 1]) if (dq_cat.std() > 1e-8 and l1_cat.std() > 1e-8) else 0.0
            # Also check +/-1 frame lag correlation to confirm 0-lag is sharpest!
            r_lag_p1 = float(np.corrcoef(dq_cat[:-1], l1_cat[1:])[0, 1]) if len(dq_cat) > 5 else 0.0
            r_lag_m1 = float(np.corrcoef(dq_cat[1:], l1_cat[:-1])[0, 1]) if len(dq_cat) > 5 else 0.0
        else:
            r_val, r_lag_p1, r_lag_m1 = 0.0, 0.0, 0.0
        per_mp4_corr.append({"file_index": fi, "kept_eps": file_kept_eps, "n_dec": n_dec, "r_lag0": round(r_val, 4), "r_lag_p1": round(r_lag_p1, 4), "r_lag_m1": round(r_lag_m1, 4)})
        if (list_pos + 1) % 5 == 0 or list_pos == 0 or list_pos == len(file_indices) - 1:
            print(
                f"  [Stage 8A] MP4 {list_pos+1:2d}/{len(file_indices)} (file-{fi:03d}): kept_eps={file_kept_eps:3d} "
                f"r(dq,L1)={r_val:.3f} (lag+1={r_lag_p1:.3f}, lag-1={r_lag_m1:.3f}) | "
                f"cumul_frames={global_off:,} cumul_eps={len(episodes_meta):,} | {time.time()-t0:.1f}s",
                flush=True,
            )
        # Clean up decoded temp MP4 from /tmp to keep container disk low
        try:
            real_mp4 = os.path.realpath(mp4_path)
            if os.path.exists(real_mp4) and str(real_mp4).startswith(str(tmp_mp4_dir)):
                os.unlink(real_mp4)
            if os.path.islink(mp4_path):
                os.unlink(mp4_path)
        except OSError:
            pass
        del file_tok, file_l1, f_toks, f_l1s

    dl_pool.shutdown(wait=False)

    all_tokens = torch.cat(kept_toks, dim=0)   # (N_kept, 64) int16
    all_states = torch.cat(kept_states, dim=0) # (N_kept, 8) float16
    all_actions = torch.cat(kept_actions, dim=0) # (N_kept, 8) float16
    assert all_tokens.shape[0] == all_states.shape[0] == all_actions.shape[0] == global_off

    # Compute overall dataset normalization stats (mean/std of states & 5fps/15fps deltas on TRAIN episodes ONLY!)
    tr_eps = [e for e in episodes_meta if not e["is_val"]]
    va_eps = [e for e in episodes_meta if e["is_val"]]
    sample_tr_s = torch.cat([all_states[e["offset"] : e["offset"] + e["length"]].float() for e in tr_eps[:1000]], dim=0)
    sample_tr_dq3 = torch.cat(
        [all_states[e["offset"] + 3 : e["offset"] + e["length"] : 3].float() - all_states[e["offset"] : e["offset"] + e["length"] - 3 : 3].float() for e in tr_eps[:1000] if e["length"] >= 10],
        dim=0,
    )
    state_mean = sample_tr_s.mean(dim=0).tolist()
    state_std = sample_tr_s.std(dim=0).clamp(min=1e-4).tolist()
    dq3_std = sample_tr_dq3.std(dim=0).clamp(min=1e-4).tolist()

    r_vals = [x["r_lag0"] for x in per_mp4_corr]
    mean_r = float(np.mean(r_vals))
    frac_r_pos = float(np.mean([v > 0.15 for v in r_vals]))
    gate_checks = {
        "frames_ge_3_5m": global_off >= 3_500_000,
        "mean_corr_gt_0_25": mean_r > 0.25,
        "frac_mp4_aligned_ge_90pct": frac_r_pos >= 0.90,
        "val_160f_eps_ge_500": sum(1 for e in va_eps if e["length"] >= 160) >= 500,
    }
    elapsed_s = time.time() - t0
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    diag = {
        "total_frames": global_off,
        "n_episodes": len(episodes_meta),
        "n_train_eps": len(tr_eps),
        "n_val_eps": len(va_eps),
        "n_val_eps_160plus": sum(1 for e in va_eps if e["length"] >= 160),
        "skipped_boundary": skipped_boundary,
        "skipped_missing_state": skipped_missing_state,
        "vq_psnr_info": vq_psnr_info,
        "mean_r_dq_pixel_l1": round(mean_r, 4),
        "min_r_dq_pixel_l1": round(float(np.min(r_vals)), 4),
        "max_r_dq_pixel_l1": round(float(np.max(r_vals)), 4),
        "frac_mp4_r_gt_0_15": round(frac_r_pos, 4),
        "norm_stats": {
            "state_mean": [round(v, 5) for v in state_mean],
            "state_std": [round(v, 5) for v in state_std],
            "dq3_std": [round(v, 5) for v in dq3_std],
        },
        "per_mp4_corr": per_mp4_corr,
        "checks": gate_checks,
        "GATE_8A_PASS": all(gate_checks.values()),
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }

    torch.save(all_tokens, out_dir / "tokens_i16.pt")
    torch.save(all_states, out_dir / "states_f16.pt")
    torch.save(all_actions, out_dir / "actions_f16.pt")
    (out_dir / "index.json").write_text(
        json.dumps(
            {
                "total_frames": global_off,
                "tokens_per_frame": 64,
                "vocab_size": 8192,
                "fps": 15,
                "state_dim": 8,
                "action_dim_raw": 8,
                "norm_stats": diag["norm_stats"],
                "vq_psnr_info": vq_psnr_info,
                "episodes": episodes_meta,
            }
        )
    )
    diag_path.write_text(json.dumps(diag, indent=2))
    vol.commit()
    print(f"\n[Stage 8A DONE] {global_off:,} frames, {len(episodes_meta):,} eps, mean_r={mean_r:.4f} | PASS={diag['GATE_8A_PASS']} | cost=${est_cost:.3f}", flush=True)
    return diag


@app.local_entrypoint()
def main(max_mp4_files: int = 45, force_recompute: bool = False) -> None:
    res = run_stage8a_expand_and_align.remote(max_mp4_files=max_mp4_files, force_recompute=force_recompute)
    out_p = Path("results/stage8a_droid_4m_diag.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p} | GATE_8A_PASS={res['GATE_8A_PASS']} | frames={res['total_frames']:,} | cost=${res['est_cost_usd']}")
