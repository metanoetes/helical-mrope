"""Stage 3A (~$0.15-$0.25 H100): Real-Video DROID Tokenization (aMUSEd-256 VQModel 8x8) & Diagnostic Gate.

Downloads 4-6 chunks of `lerobot/droid_1.0.1` (`exterior_1_left`, 15 fps RGB) + episode metadata,
tokenizes >= 1.0M real frames into 8x8 = 64 discrete VQ codes (V=8,192) on persistent Modal volume
`constellation-hf-cache` (`/vol/droid_vq8x8_v1/`), and evaluates all 5 Area-Chair Stage 3A gates
(D1 volume, D2 static-patch rate >= 55%, D3 A-B-A 1-frame flicker <= 15%, D4 reexpose_24+ >= 2000,
and D5 untrained `g_frame` rms vs lse vs multiscale_bg SNR).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

APP_NAME = "helical-mrope-stage3a-droid"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30  # calibrated all-in H100 billing rate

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
    .add_local_dir(
        str(Path(__file__).resolve().parent / "helical_mrope"),
        remote_path="/root/helical_mrope",
    )
)


def _ep_is_val(ep_idx: int) -> bool:
    h = int(hashlib.sha256(str(int(ep_idx)).encode()).hexdigest()[:8], 16)
    return (h % 100) >= 85


@app.function(
    image=image,
    gpu="H100",
    timeout=900,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage3a_tokenize_and_diagnose(
    max_mp4_files: int = 4,
    target_frames: int = 1_100_000,
    encode_bs: int = 512,
    force_retokenize: bool = False,
) -> Dict[str, Any]:
    import av
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download

    import sys
    sys.path.insert(0, "/root")
    from helical_mrope.mrope_gqa import HelicalMRoPEGQA

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    out_dir = Path("/vol/droid_vq8x8_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "index.json"
    tokens_path = out_dir / "tokens_i16.pt"

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    if tokens_path.exists() and meta_path.exists() and not force_retokenize:
        print(f"[Stage 3A] Reusing cached tokenized dataset at {out_dir}", flush=True)
        index = json.loads(meta_path.read_text())
        all_tokens = torch.load(tokens_path, map_location="cpu", weights_only=True)
    else:
        print("[Stage 3A] Loading amused/amused-256 VQModel (bfloat16 to prevent fp16 overflow!)...", flush=True)
        vq = VQModel.from_pretrained(
            "amused/amused-256",
            subfolder="vqvae",
            torch_dtype=torch.bfloat16,
        ).to(device).eval()

        # Quick sanity check on spatial downsample factor (128x128 -> 8x8) & finite latents
        with torch.no_grad():
            dummy = torch.zeros(2, 3, 128, 128, device=device, dtype=torch.bfloat16)
            lat = vq.encode(dummy).latents
            assert torch.isfinite(lat).all(), "VQModel produced non-finite latents in bfloat16!"
            _, _, (_, _, idx_d) = vq.quantize(lat)
            print(f"[Stage 3A] VQModel sanity: latent={tuple(lat.shape)}, indices={tuple(idx_d.shape)}, min/max={int(idx_d.min())}/{int(idx_d.max())}", flush=True)
            assert lat.shape[-2:] == (8, 8), f"Expected 8x8 latent, got {lat.shape}"

        print("[Stage 3A] Downloading DROID episode metadata parquet...", flush=True)
        ep_pq = hf_hub_download(
            repo_id="lerobot/droid_1.0.1",
            repo_type="dataset",
            filename="meta/episodes/chunk-000/file-000.parquet",
        )
        tbl = pq.read_table(ep_pq)
        cols = tbl.column_names
        print(f"[Stage 3A] Episode parquet rows={tbl.num_rows}, sample cols={cols[:15]}", flush=True)

        # Locate exact LeRobot v3.0 video mapping columns for exterior_1_left
        vkey = "observation.images.exterior_1_left"
        c_chunk = f"videos/{vkey}/chunk_index"
        c_file = f"videos/{vkey}/file_index"
        c_from = f"videos/{vkey}/from_timestamp"
        c_to = f"videos/{vkey}/to_timestamp"
        for req_c in ("episode_index", "length", c_chunk, c_file, c_from, c_to):
            assert req_c in cols, f"Missing expected column {req_c}; available: {[c for c in cols if 'exterior_1_left' in c or 'ep' in c or 'len' in c]}"

        ep_idx_col = tbl["episode_index"].to_pylist()
        ep_len_col = tbl["length"].to_pylist()
        chunk_col = tbl[c_chunk].to_pylist()
        file_col = tbl[c_file].to_pylist()
        from_col = tbl[c_from].to_pylist()
        to_col = tbl[c_to].to_pylist()

        # Group episodes by file_index inside chunk-000
        by_file: Dict[int, List[Tuple[int, int, float, float]]] = {}
        for ei, el, ci, fi, ft, tt in zip(ep_idx_col, ep_len_col, chunk_col, file_col, from_col, to_col):
            if int(ci) == 0 and int(fi) < max_mp4_files:
                by_file.setdefault(int(fi), []).append((int(ei), int(el), float(ft), float(tt)))

        for fi in sorted(by_file):
            by_file[fi].sort(key=lambda r: r[2])  # sort by from_timestamp

        all_token_chunks: List[torch.Tensor] = []
        episodes_meta: List[Dict[str, Any]] = []
        global_frame_offset = 0

        use_m11 = [False]
        vq_psnr_info: Dict[str, Any] = {}

        @torch.no_grad()
        def _encode_batch(frames_np: List[np.ndarray]) -> torch.Tensor:
            arr = np.stack(frames_np, axis=0)  # (B, H, W, 3)
            x = torch.from_numpy(arr).to(device=device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0  # [0, 1]
            x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
            x_in = (x * 2.0 - 1.0) if use_m11[0] else x
            lat = vq.encode(x_in).latents
            _, _, (_, _, indices) = vq.quantize(lat)
            return indices.reshape(len(frames_np), 64).to(torch.int16).cpu()

        # Prefetch all requested mp4 files (cached on /vol/hf_cache) and decode in parallel worker threads
        import concurrent.futures as cf

        file_indices = sorted(by_file.keys())
        mp4_paths: Dict[int, str] = {}
        for fi in file_indices:
            mp4_rel = f"videos/{vkey}/chunk-000/file-{fi:03d}.mp4"
            mp4_paths[fi] = hf_hub_download(
                repo_id="lerobot/droid_1.0.1",
                repo_type="dataset",
                filename=mp4_rel,
            )
        print(f"[Stage 3A] Ready {len(mp4_paths)} mp4 files in {time.time()-t0:.1f}s.", flush=True)

        # Check exact VQModel input range ([-1,1] vs [0,1]) in float32 + bfloat16 on first frame of file-000!
        c0 = av.open(mp4_paths[file_indices[0]])
        s0 = c0.streams.video[0]
        first_img = next(c0.decode(s0)).to_ndarray(format="rgb24")
        c0.close()
        with torch.no_grad():
            t_img = torch.from_numpy(first_img).unsqueeze(0).permute(0, 3, 1, 2).to(device, torch.bfloat16) / 255.0
            t_img = F.interpolate(t_img, size=(128, 128), mode="bilinear", align_corners=False)
            r_m11 = ((vq(t_img * 2.0 - 1.0).sample.float().clamp(-1, 1) + 1.0) * 0.5)
            r_01 = vq(t_img).sample.float().clamp(0, 1)
            t_f32 = t_img.float()
            mse_m11 = float((r_m11 - t_f32).pow(2).mean().item())
            mse_01 = float((r_01 - t_f32).pow(2).mean().item())
            psnr_m11 = float(-10.0 * np.log10(max(mse_m11, 1e-8)))
            psnr_01 = float(-10.0 * np.log10(max(mse_01, 1e-8)))
            use_m11[0] = psnr_m11 > psnr_01
            best_psnr = max(psnr_m11, psnr_01)
            vq_psnr_info = {
                "psnr_m11_db": round(psnr_m11, 2),
                "psnr_01_db": round(psnr_01, 2),
                "selected_range": "[-1,1]" if use_m11[0] else "[0,1]",
            }
            print(f"[Stage 3A] VQModel bfloat16 input range check: {vq_psnr_info}", flush=True)
            assert np.isfinite(best_psnr) and best_psnr > 18.0, f"VQModel reconstruction failed: {vq_psnr_info}"

        # Streaming bounded-RAM producer-consumer pipeline (peak RAM < 400 MB, 0 OOM risk!)
        import queue
        import threading

        @torch.no_grad()
        def _encode_stacked_chunk(arr: np.ndarray) -> torch.Tensor:
            x = torch.from_numpy(arr).to(device=device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
            x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
            x_in = (x * 2.0 - 1.0) if use_m11[0] else x
            lat = vq.encode(x_in).latents
            _, _, (_, _, indices) = vq.quantize(lat)
            return indices.reshape(arr.shape[0], 64).to(torch.int16).cpu()

        for fi in file_indices:
            if global_frame_offset >= target_frames:
                break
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

            th = threading.Thread(target=_producer, args=(mp4_paths[fi],), daemon=True)
            th.start()
            file_toks: List[torch.Tensor] = []
            while True:
                item = q_batches.get()
                if item is None:
                    break
                file_toks.append(_encode_stacked_chunk(item))
            th.join()
            if dec_err:
                raise dec_err[0]
            n_decoded = dec_count[0]

            file_tensor = torch.cat(file_toks, dim=0)  # (N_file, 64) int16
            ep_rows = by_file[fi]
            sum_ep_lens = sum(r[1] for r in ep_rows)
            print(
                f"[Stage 3A] file-{fi:03d}: decoded={n_decoded:,} frames, meta_ep_count={len(ep_rows)}, "
                f"sum_meta_len={sum_ep_lens:,} (diff={n_decoded - sum_ep_lens}), uniq_sample={int(torch.unique(file_tensor[:1000]).numel())}",
                flush=True,
            )

            cursor = 0
            for ei, el, ft, tt in ep_rows:
                start_f = int(round(ft * 15.0))
                end_f = start_f + el
                if abs(start_f - cursor) > 2:
                    start_f = cursor
                    end_f = start_f + el
                if end_f > n_decoded:
                    break
                if el >= 24:
                    episodes_meta.append(
                        {
                            "episode_index": ei,
                            "offset": global_frame_offset + start_f,
                            "length": el,
                            "is_val": _ep_is_val(ei),
                            "file_index": fi,
                        }
                    )
                cursor = end_f

            all_token_chunks.append(file_tensor)
            global_frame_offset += n_decoded
            print(f"[Stage 3A] Cumulative frames={global_frame_offset:,}, episodes={len(episodes_meta):,}, elapsed={time.time()-t0:.1f}s", flush=True)

        all_tokens = torch.cat(all_token_chunks, dim=0)  # (N_total, 64) uint16
        index = {
            "total_frames": int(all_tokens.shape[0]),
            "tokens_per_frame": 64,
            "vocab_size": 8192,
            "fps": 15,
            "vq_psnr_info": vq_psnr_info,
            "episodes": episodes_meta,
        }
        torch.save(all_tokens, tokens_path)
        meta_path.write_text(json.dumps(index, indent=2))
        vol.commit()
        print(f"[Stage 3A] Saved {tokens_path} ({all_tokens.numel()*2/1e6:.1f} MB) and committed volume.", flush=True)

    # ===== STAGE 3A DIAGNOSTIC GATE EVALUATION (D1-D5) =====
    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if not e["is_val"]]
    val_eps = [e for e in eps_all if e["is_val"]]
    val_long_160 = [e for e in val_eps if e["length"] >= 160]
    train_long_72 = [e for e in train_eps if e["length"] >= 72]

    # D2 & D3: Static-patch rate & A-B-A 1-frame flicker rate on held-out val episodes
    same_15_num, same_15_den = 0, 0
    aba_15_num, aba_15_den = 0, 0
    same_5_num, same_5_den = 0, 0
    unique_codes = set()

    sample_val = val_eps[: min(300, len(val_eps))]
    for e in sample_val:
        seq = all_tokens[e["offset"] : e["offset"] + e["length"]].to(torch.int32)  # (L, 64)
        unique_codes.update(seq[::5].reshape(-1).tolist())
        if seq.shape[0] >= 3:
            eq_prev = (seq[1:] == seq[:-1])
            same_15_num += int(eq_prev.sum().item())
            same_15_den += int(eq_prev.numel())

            aba = (seq[:-2] == seq[2:]) & (seq[1:-1] != seq[:-2])
            aba_15_num += int(aba.sum().item())
            aba_15_den += int(aba.numel())
        seq5 = seq[::3]
        if seq5.shape[0] >= 2:
            eq5 = (seq5[1:] == seq5[:-1])
            same_5_num += int(eq5.sum().item())
            same_5_den += int(eq5.numel())

    static_rate_15fps = same_15_num / max(1, same_15_den)
    flicker_aba_15fps = aba_15_num / max(1, aba_15_den)
    static_rate_5fps = same_5_num / max(1, same_5_den)

    # D4: Natural occlusion re-exposure token density on val_long_160 (first 144 frames)
    reexpose_24_count = 0
    mid_reexpose_24_count = 0
    changed_144_count = 0
    eval_long_eps = val_long_160[: min(128, len(val_long_160))]
    for e in eval_long_eps:
        seq = all_tokens[e["offset"] : e["offset"] + 144].to(torch.int32).numpy()  # (144, 64)
        for p in range(64):
            col = seq[:, p]
            seen_all = set()
            seen_mid = set()
            for f in range(24, 144):
                seen_all.add(int(col[f - 24]))
                if f - 24 >= 2:
                    seen_mid.add(int(col[f - 24]))
                c = int(col[f])
                if c != int(col[f - 1]):
                    changed_144_count += 1
                    if c != int(col[f - 2]):
                        if c in seen_all:
                            reexpose_24_count += 1
                        if c in seen_mid:
                            mid_reexpose_24_count += 1

    # D5: Untrained g_frame (rms vs lse vs multiscale_bg) & g_patch SNR on real 15fps clips vs static holds!
    torch.manual_seed(42)
    emb = torch.nn.Embedding(8192, 512).to(device)
    torch.nn.init.normal_(emb.weight, std=1.0 / (512 ** 0.5))
    snr_table: Dict[str, Any] = {}
    clip_list = []
    for e in eval_long_eps[:16]:
        clip_list.append(all_tokens[e["offset"] : e["offset"] + 48].to(torch.long))
    real_batch = torch.stack(clip_list, dim=0).reshape(len(clip_list), 48 * 64).to(device)  # (16, 48*64)
    # Build static hold version: frame 0 repeated 48 times!
    static_batch = real_batch[:, :64].repeat(1, 48)
    # Build 12 real + 24 static + 12 real pause version!
    pause_batch = torch.cat(
        [real_batch[:, : 12 * 64], real_batch[:, 11 * 64 : 12 * 64].repeat(1, 24), real_batch[:, 12 * 64 : 24 * 64]],
        dim=1,
    )

    with torch.no_grad():
        x_real = emb(real_batch)
        x_static = emb(static_batch)
        x_pause = emb(pause_batch)
        for pool_mode in ("rms", "lse", "multiscale_bg"):
            torch.manual_seed(42)
            attn = HelicalMRoPEGQA(
                d_model=512,
                n_heads=8,
                n_kv_heads=4,
                d_head=64,
                d_gate=32,
                mrope_section=(6, 12, 12),
                coarse_grid=(8, 8),
                rope_base=10_000.0,
                value_mode="none",
                slot_pool_mode=pool_mode,
                qk_norm=True,
                n_zero_floor_groups=3,
                has_ruler_group=True,
                ruler_window_frames=2,
                enable_jacobian=True,
                jacobian_eps=1e-4,
                ar_raster_causal=True,
            ).to(device).eval()
            _, d_real = attn(x_real, n_frames=48, grid_hw=(8, 8), return_diagnostics=True)
            _, d_stat = attn(x_static, n_frames=48, grid_hw=(8, 8), return_diagnostics=True)
            _, d_paus = attn(x_pause, n_frames=48, grid_hw=(8, 8), return_diagnostics=True)
            assert d_real and d_stat and d_paus
            # Look at memory KV groups 0, 1, 2 (zero floor!)
            gf_real = float(d_real["g_frame"][:, :3, 12:].mean().item())
            gf_stat = float(d_stat["g_frame"][:, :3, 12:].mean().item())
            gf_pause_hold = float(d_paus["g_frame"][:, :3, 20:36].mean().item())
            gf_pause_resume = float(d_paus["g_frame"][:, :3, 36:40].mean().item())
            gp_real_zero_frac = float((d_real["g_mass"][:, :3, 12 * 64 :] <= 0.05).float().mean().item())
            gp_stat_zero_frac = float((d_stat["g_mass"][:, :3, 12 * 64 :] <= 0.05).float().mean().item())
            snr_table[pool_mode] = {
                "g_frame_real_mean": round(gf_real, 4),
                "g_frame_static_tail": round(gf_stat, 5),
                "g_frame_pause_hold": round(gf_pause_hold, 5),
                "g_frame_pause_resume": round(gf_pause_resume, 4),
                "pause_snr_resume_over_hold": round(gf_pause_resume / max(gf_pause_hold, 1e-5), 1),
                "g_patch_real_evictable_frac_tau005": round(gp_real_zero_frac, 4),
                "g_patch_static_evictable_frac_tau005": round(gp_stat_zero_frac, 4),
            }

    elapsed = round(time.time() - t0, 1)
    est_cost = round((elapsed / 3600.0) * H100_RATE_PER_HR, 4)

    gates = {
        "D1_volume_pass": (index["total_frames"] >= 800_000) and (len(val_long_160) >= 100),
        "D2_static_15fps_ge_55pct": static_rate_15fps >= 0.55,
        "D3_flicker_aba_le_15pct": flicker_aba_15fps <= 0.15,
        "D4_reexpose_signal_pass": (reexpose_24_count >= 2000) and (mid_reexpose_24_count >= 500),
    }
    gates["ALL_PASS"] = all(gates.values())

    report = {
        "elapsed_s": elapsed,
        "est_cost_usd": est_cost,
        "vq_psnr_info": index.get("vq_psnr_info", {}),
        "total_frames": index["total_frames"],
        "total_raw_tokens": index["total_frames"] * 64,
        "n_episodes_total": len(eps_all),
        "n_train_episodes": len(train_eps),
        "n_train_episodes_ge72f": len(train_long_72),
        "n_val_episodes": len(val_eps),
        "n_val_episodes_ge160f": len(val_long_160),
        "unique_codes_used": len(unique_codes),
        "static_patch_rate_15fps": round(static_rate_15fps, 4),
        "static_patch_rate_5fps": round(static_rate_5fps, 4),
        "flicker_aba_15fps": round(flicker_aba_15fps, 4),
        "eval_long_eps_checked": len(eval_long_eps),
        "changed_tokens_144f": changed_144_count,
        "reexpose_24_tokens": reexpose_24_count,
        "mid_reexpose_24_tokens": mid_reexpose_24_count,
        "snr_by_pool_mode": snr_table,
        "gates": gates,
    }
    print("\n=== STAGE 3A DIAGNOSTIC REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main(max_mp4_files: int = 9, target_frames: int = 850_000, force_retokenize: bool = False):
    rep = run_stage3a_tokenize_and_diagnose.remote(
        max_mp4_files=max_mp4_files,
        target_frames=target_frames,
        force_retokenize=force_retokenize,
    )
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3a_droid_diag.json").write_text(json.dumps(rep, indent=2))
    print(f"Saved local report to {out_dir / 'stage3a_droid_diag.json'} (cost ~${rep['est_cost_usd']:.3f})")
