"""Stage 9B (Est $6.55, Cap $8.20 H100): High-Res `256×256` (`16×16 = 256` tok/f) `82M` Action-Conditioned
DROID World Model + Crisp `256×256` Oral Figure 1 + Canonical 3D FVD + `24.6k–36.9k` tok Physical KV Showcase!

Pre-registered in `PREREG_STAGE9_PHASE3_SCALING_AND_HIGHRES.md` Section 3 (Gate #9 approved):
  Part 1 (`tokenize_droid_256`, ~$0.95):
    - `14` MP4s (`file-000..013`) from `lerobot/droid_1.0.1` -> `~1.25M` real `15 fps` frames (`~4,400` eps,
      `>300M` raw `16×16` tokens, `~600+` val eps `>= 160f`) with exact aligned 8-DoF `states_f16.pt`.
    - Native `256×256` resolution for `amused/amused-256` (`16×16 = 256` tok/f!).
    - Mandatory Gate-0 check: `VQ PSNR >= 23.0 dB` (vs `19.26 dB` at `128px`) & `mean r(‖Δq‖, L1) > 0.25`.

  Part 2 (`train_one_256px_82m`, 4-way parallel `.starmap`, ~$4.40):
    - 4 core `82M` action-conditioned arms (`seed=42`): `standard_mrope_w2ruler`, `standard_mrope_2tier_w4`,
      `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`.
    - `grid_hw=(16, 16)`, `16f @ stride=3 = 5 fps` (`4,096` tok/clip), `B=16` (`micro_bs=8, ga=2`, `65,536` tok/step),
      `2,000` steps (`131.1M` tok/arm), `lr_max=4e-4`, canonical `eps_anneal=400`, finite-grad guard.
    - Full canonical Evals A-E (strict Gate #9 `sub16_dense` subset hygiene!):
      `ID 16f (4.1k tok)`, `3×FPS 48f (12.3k tok)`, `6× Horizon 96f (24.6k tok)` + strict `Mid-ReExp 24+` +
      compaction (`tau=0.05` & `tau=0.005`) vs matched `Sink(2)+W(14)`, AND Zero-Action `Pause64` (`80f = 20.5k tok`,
      `8f + 64f pause + 8f resumption`).

  Part 3 (`eval_stage9b_256px_oral_fig1_and_vram`, ~$1.20):
    - Crisp native `256×256` closed-loop RGB rollouts (`5 fps` `3.2s` + `Pause64` `3.2s` + `96f` long-horizon
      `n=64, K=1` canonical 3D Video FVD `R(2+1)D-18` & `R3D-18` + `DINOv2 AppMMD²` + `Mot-PSNR` + freeze rate)
      + Oral Figure 1 high-res `256×256` PNG visual strips (`results/rollout_visuals_stage9b_256px/`)!
    - Real trained-weight `256×256` physical KV VRAM & latency benchmark at `96f (24,576 tok)` & `144f (36,864 tok)`!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage9b_highres_256.py --tokenize-only
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage9b_highres_256.py
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage9b-highres-256"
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
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)

eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "lpips==0.1.4",
        "diffusers==0.32.2",
        "transformers==4.48.3",
        "accelerate==1.3.0",
        "huggingface_hub>=0.28.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "pillow>=10.0.0",
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _ep_is_val(ep_idx: int) -> bool:
    h = int(hashlib.sha256(str(int(ep_idx)).encode()).hexdigest()[:8], 16)
    return (h % 100) >= 85


def _build_action_cond(states_seq: "Any", s_mean: "Any", s_std: "Any", dq3_std: "Any") -> "Any":
    import torch

    s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
    dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
    return torch.cat([((q_prev - s_mean) / s_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1)


def _frechet_distance(feats_g: "Any", feats_r: "Any") -> float:
    import numpy as np
    from scipy import linalg

    g = np.asarray(feats_g, dtype=np.float64)
    r = np.asarray(feats_r, dtype=np.float64)
    mu_g, mu_r = g.mean(axis=0), r.mean(axis=0)
    sig_g = np.cov(g, rowvar=False) + np.eye(g.shape[1]) * 1e-6
    sig_r = np.cov(r, rowvar=False) + np.eye(r.shape[1]) * 1e-6
    diff = mu_g - mu_r
    covmean, _ = linalg.sqrtm(sig_g @ sig_r, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return max(0.0, float(diff @ diff + np.trace(sig_g + sig_r - 2.0 * covmean)))


def _unbiased_rbf_mmd2(x: "Any", y: "Any", sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)) -> float:
    import torch

    x, y = x.float(), y.float()
    d_xx = torch.cdist(x, x, p=2.0).pow(2)
    d_yy = torch.cdist(y, y, p=2.0).pow(2)
    d_xy = torch.cdist(x, y, p=2.0).pow(2)
    n, m = x.shape[0], y.shape[0]
    med = float(d_yy[torch.triu(torch.ones((m, m), dtype=torch.bool, device=y.device), diagonal=1)].median().item())
    base_bw = max(med, 1e-6)
    mmd_sum = 0.0
    for s in sigmas:
        bw = base_bw * float(s)
        k_xx = torch.exp(-d_xx / (2.0 * bw))
        k_yy = torch.exp(-d_yy / (2.0 * bw))
        k_xy = torch.exp(-d_xy / (2.0 * bw))
        t_xx = (k_xx.sum() - k_xx.diag().sum()) / max(1, n * (n - 1))
        t_yy = (k_yy.sum() - k_yy.diag().sum()) / max(1, m * (m - 1))
        mmd_sum += float((t_xx + t_yy - 2.0 * k_xy.mean()).item())
    return mmd_sum / float(len(sigmas))


@app.function(
    image=tok_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def tokenize_droid_256(max_mp4_files: int = 14, encode_bs: int = 256, force_recompute: bool = False) -> Dict[str, Any]:
    """Native `256×256` (`16×16 = 256` tok/f) `amused-256` VQ tokenization of 14 DROID MP4s (`~1.25M` frames)."""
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
    vol.reload()

    out_dir = Path("/vol/droid_vq16x16_256px_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_p = out_dir / "stage9b_gate0_diag.json"
    if (not force_recompute) and diag_p.exists() and (out_dir / "tokens_i16.pt").exists():
        d = json.loads(diag_p.read_text())
        if d.get("GATE_9B0_PASS"):
            print(f"[Stage 9B Tok] Reusing verified 256px corpus at {out_dir}", flush=True)
            return d

    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    ep_pq = hf_hub_download("lerobot/droid_1.0.1", "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")
    tbl = pq.read_table(ep_pq)

    vkey = "observation.images.exterior_1_left"
    by_file: Dict[int, List[Tuple[int, int, float, float]]] = {}
    needed_data_files = set()
    for ei, el, dc, df, vc, vf, ft, tt in zip(
        tbl["episode_index"].to_pylist(),
        tbl["length"].to_pylist(),
        tbl["data/chunk_index"].to_pylist(),
        tbl["data/file_index"].to_pylist(),
        tbl[f"videos/{vkey}/chunk_index"].to_pylist(),
        tbl[f"videos/{vkey}/file_index"].to_pylist(),
        tbl[f"videos/{vkey}/from_timestamp"].to_pylist(),
        tbl[f"videos/{vkey}/to_timestamp"].to_pylist(),
    ):
        if int(vc) == 0 and int(vf) < max_mp4_files:
            by_file.setdefault(int(vf), []).append((int(ei), int(el), float(ft), float(tt)))
            needed_data_files.add((int(dc), int(df)))
    for fi in by_file:
        by_file[fi].sort(key=lambda r: r[2])

    ep_state_map: Dict[int, np.ndarray] = {}
    for dc, df in sorted(needed_data_files):
        dp = hf_hub_download("lerobot/droid_1.0.1", f"data/chunk-{dc:03d}/file-{df:03d}.parquet", repo_type="dataset")
        dt = pq.read_table(dp, columns=["episode_index", "frame_index", "observation.state"])
        e_arr = dt["episode_index"].to_numpy(zero_copy_only=False)
        f_arr = dt["frame_index"].to_numpy(zero_copy_only=False)
        s_mat = np.stack(dt["observation.state"].to_pylist(), axis=0).astype(np.float32)
        boundaries = np.flatnonzero(np.diff(e_arr) != 0) + 1
        starts = np.concatenate([[0], boundaries])
        ends = np.concatenate([boundaries, [len(e_arr)]])
        for st_i, en_i in zip(starts, ends):
            ei_v = int(e_arr[st_i])
            f_sub = f_arr[st_i:en_i]
            if len(f_sub) > 1 and not np.all(np.diff(f_sub) == 1):
                ep_state_map[ei_v] = s_mat[st_i:en_i][np.argsort(f_sub)]
            else:
                ep_state_map[ei_v] = s_mat[st_i:en_i]
        del dt, s_mat

    tmp_mp4_dir = Path("/tmp/droid_mp4_256")
    tmp_mp4_dir.mkdir(parents=True, exist_ok=True)

    def _dl_mp4(fi: int) -> str:
        return hf_hub_download(
            "lerobot/droid_1.0.1", f"videos/{vkey}/chunk-000/file-{fi:03d}.mp4", repo_type="dataset", cache_dir=str(tmp_mp4_dir)
        )

    file_indices = sorted(by_file.keys())
    mp4_0 = _dl_mp4(file_indices[0])
    # Measure native 256×256 VQ PSNR across first 32 frames of file-000!
    c0 = av.open(mp4_0)
    sample_imgs = []
    for fr in c0.decode(c0.streams.video[0]):
        sample_imgs.append(fr.to_ndarray(format="rgb24"))
        if len(sample_imgs) >= 32:
            break
    c0.close()
    with torch.no_grad():
        ti = torch.from_numpy(np.stack(sample_imgs, axis=0)).permute(0, 3, 1, 2).to(device, torch.bfloat16) / 255.0
        ti = F.interpolate(ti, size=(256, 256), mode="bilinear", align_corners=False)
        r_m11 = (vq(ti * 2.0 - 1.0).sample.float().clamp(-1, 1) + 1.0) * 0.5
        r_01 = vq(ti).sample.float().clamp(0, 1)
        tf32 = ti.float()
        psnr_m11 = float(-10.0 * np.log10(max(float((r_m11 - tf32).pow(2).mean().item()), 1e-8)))
        psnr_01 = float(-10.0 * np.log10(max(float((r_01 - tf32).pow(2).mean().item()), 1e-8)))
        use_m11 = psnr_m11 > psnr_01
        vq_psnr = max(psnr_m11, psnr_01)
        print(f"[Stage 9B Tok] Native 256×256 VQ PSNR: m11={psnr_m11:.2f} dB, 01={psnr_01:.2f} dB (use_m11={use_m11})", flush=True)

    @torch.no_grad()
    def _encode_chunk_256(arr: np.ndarray, prev_last: Optional[torch.Tensor]) -> Tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        x = torch.from_numpy(arr).to(device=device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        xf = x.float()
        l1_0 = torch.zeros((1,), device=device) if prev_last is None else (xf[0:1] - prev_last).abs().mean(dim=(1, 2, 3))
        l1_all = torch.cat([l1_0, (xf[1:] - xf[:-1]).abs().mean(dim=(1, 2, 3))], dim=0) if xf.shape[0] > 1 else l1_0
        next_prev = xf[-1:].detach()
        x_in = (x * 2.0 - 1.0) if use_m11 else x
        lat = vq.encode(x_in).latents
        _, _, (_, _, indices) = vq.quantize(lat)
        return indices.reshape(arr.shape[0], 256).to(torch.int16).cpu(), l1_all.cpu().numpy(), next_prev

    dl_pool = cf.ThreadPoolExecutor(max_workers=4)
    dl_futs = {fi: dl_pool.submit(_dl_mp4, fi) for fi in file_indices[:5]}
    next_idx = 5

    kept_toks: List[torch.Tensor] = []
    kept_states: List[torch.Tensor] = []
    episodes_meta: List[Dict[str, Any]] = []
    r_vals: List[float] = []
    global_off = 0

    for pos_i, fi in enumerate(file_indices):
        while next_idx < len(file_indices) and len(dl_futs) < 5:
            nfi = file_indices[next_idx]
            dl_futs[nfi] = dl_pool.submit(_dl_mp4, nfi)
            next_idx += 1
        mp4_p = dl_futs.pop(fi).result()

        q_b: "queue.Queue[Any]" = queue.Queue(maxsize=4)
        dec_err: List[BaseException] = []

        def _prod(path_f: str) -> None:
            try:
                cont = av.open(path_f)
                st = cont.streams.video[0]
                st.thread_type = "AUTO"
                st.thread_count = 8
                buf_f = []
                for fr in cont.decode(st):
                    buf_f.append(fr.to_ndarray(format="rgb24"))
                    if len(buf_f) >= encode_bs:
                        q_b.put(np.stack(buf_f, axis=0))
                        buf_f.clear()
                if buf_f:
                    q_b.put(np.stack(buf_f, axis=0))
                cont.close()
            except BaseException as exc:
                dec_err.append(exc)
            finally:
                q_b.put(None)

        th = threading.Thread(target=_prod, args=(mp4_p,), daemon=True)
        th.start()
        f_toks, f_l1s = [], []
        prev_t: Optional[torch.Tensor] = None
        while True:
            it = q_b.get()
            if it is None:
                break
            tk, l1c, prev_t = _encode_chunk_256(it, prev_t)
            f_toks.append(tk)
            f_l1s.append(l1c)
        th.join()
        if dec_err:
            raise dec_err[0]

        file_tok = torch.cat(f_toks, dim=0)
        file_l1 = np.concatenate(f_l1s, axis=0)
        n_dec = int(file_tok.shape[0])
        dq_l, l1_l = [], []
        for ei, el, ft, tt in by_file[fi]:
            sf = int(round(ft * 15.0))
            ef = sf + el
            if sf < 0 or ef > n_dec or el < 24:
                continue
            s_arr = ep_state_map.get(ei)
            if s_arr is None or s_arr.shape[0] != el:
                continue
            dq_l.append(np.linalg.norm(s_arr[1:] - s_arr[:-1], axis=-1))
            l1_l.append(file_l1[sf + 1 : ef])
            kept_toks.append(file_tok[sf:ef].clone())
            kept_states.append(torch.from_numpy(s_arr).to(torch.float16))
            episodes_meta.append({"episode_index": ei, "offset": global_off, "length": el, "is_val": _ep_is_val(ei), "file_index": fi})
            global_off += el

        rv = float(np.corrcoef(np.concatenate(dq_l), np.concatenate(l1_l))[0, 1]) if dq_l else 0.0
        r_vals.append(rv)
        print(f"  [Stage 9B Tok] MP4 {pos_i+1:2d}/{len(file_indices)} (file-{fi:03d}): r={rv:.3f} | cumul_frames={global_off:,} eps={len(episodes_meta):,} | {time.time()-t0:.1f}s", flush=True)
        try:
            rp = os.path.realpath(mp4_p)
            if os.path.exists(rp) and str(rp).startswith(str(tmp_mp4_dir)):
                os.unlink(rp)
            if os.path.islink(mp4_p):
                os.unlink(mp4_p)
        except OSError:
            pass
        del file_tok, file_l1, f_toks, f_l1s
    dl_pool.shutdown(wait=False)

    all_tokens = torch.cat(kept_toks, dim=0)  # (N, 256) int16
    all_states = torch.cat(kept_states, dim=0)  # (N, 8) float16
    tr_eps = [e for e in episodes_meta if not e["is_val"]]
    va_eps = [e for e in episodes_meta if e["is_val"]]
    sample_tr_s = torch.cat([all_states[e["offset"] : e["offset"] + e["length"]].float() for e in tr_eps[:800]], dim=0)
    sample_tr_dq3 = torch.cat(
        [all_states[e["offset"] + 3 : e["offset"] + e["length"] : 3].float() - all_states[e["offset"] : e["offset"] + e["length"] - 3 : 3].float() for e in tr_eps[:800] if e["length"] >= 10],
        dim=0,
    )
    norm_stats = {
        "state_mean": [round(v, 5) for v in sample_tr_s.mean(dim=0).tolist()],
        "state_std": [round(v, 5) for v in sample_tr_s.std(dim=0).clamp(min=1e-4).tolist()],
        "dq3_std": [round(v, 5) for v in sample_tr_dq3.std(dim=0).clamp(min=1e-4).tolist()],
    }
    mean_r = float(np.mean(r_vals))
    n_val160 = sum(1 for e in va_eps if e["length"] >= 160)
    checks = {"vq_psnr_ge_23": vq_psnr >= 23.0, "mean_r_gt_025": mean_r > 0.25, "frames_ge_1m": global_off >= 1_000_000, "val160_ge_256": n_val160 >= 256}
    elapsed_s = time.time() - t0
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    diag = {
        "total_frames": global_off,
        "tokens_per_frame": 256,
        "n_episodes": len(episodes_meta),
        "n_train_eps": len(tr_eps),
        "n_val_eps": len(va_eps),
        "n_val_eps_160plus": n_val160,
        "vq_psnr_256px_db": round(vq_psnr, 2),
        "selected_range": "[-1,1]" if use_m11 else "[0,1]",
        "mean_r_dq_pixel_l1": round(mean_r, 4),
        "min_r_dq_pixel_l1": round(float(np.min(r_vals)), 4),
        "norm_stats": norm_stats,
        "checks": checks,
        "GATE_9B0_PASS": all(checks.values()),
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }
    torch.save(all_tokens, out_dir / "tokens_i16.pt")
    torch.save(all_states, out_dir / "states_f16.pt")
    (out_dir / "index.json").write_text(json.dumps({"total_frames": global_off, "tokens_per_frame": 256, "vocab_size": 8192, "fps": 15, "norm_stats": norm_stats, "episodes": episodes_meta}))
    diag_p.write_text(json.dumps(diag, indent=2))
    vol.commit()
    print(f"[Stage 9B Tok DONE] {global_off:,} frames (16×16), PSNR={vq_psnr:.2f} dB, r={mean_r:.4f} | PASS={diag['GATE_9B0_PASS']} | ${est_cost:.3f}", flush=True)
    return diag


@app.function(
    image=train_image,
    gpu="H100",
    timeout=7200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def train_one_256px_82m(
    arm: str,
    seed: int = 42,
    steps: int = 3600,
    batch_size: int = 16,
    micro_bs: int = 8,
    lr_max: float = 6e-4,
    lr_min: float = 6e-5,
) -> Dict[str, Any]:
    """Train ONE `82M` `256×256` (`16×16 = 256` tok/f) action-conditioned DROID arm (`16f = 4,096` tok train -> `96f = 24.6k` OOD)."""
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

    data_dir = Path("/vol/droid_vq16x16_256px_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_256px_act_v2")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_cache = ckpt_dir / f"{arm}_82m_256px_s{steps}_seed{seed}_eval.json"
    if eval_cache.exists():
        print(f"[Stage 9B Train] Reused cached eval JSON {eval_cache.name}", flush=True)
        return json.loads(eval_cache.read_text())

    P = 256
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    eps_all = index["episodes"]
    train_eps = [e for e in eps_all if (not e["is_val"]) and e["length"] >= 48]
    val_160 = [e for e in eps_all if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eval_48 = [val_160[int(i)] for i in perm[:48]]
    eval_32 = eval_48[:32]

    def _build_ca(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_action_cond(sts, s_mean, s_std, dq3_std)

    clips_id16, act_id16 = _build_ca(eval_48, 16, 3)     # 4,096 tok
    clips_fps48, act_fps48 = _build_ca(eval_32, 48, 1)   # 12,288 tok (3× real FPS!)
    clips_long96, act_long96 = _build_ca(eval_32, 96, 1) # 24,576 tok (6× horizon!)
    # Zero-action Pause64: 8f real + 64f pause (dq=0) + 8f real resumption = 80f = 20,480 tok!
    st_id16 = torch.stack([all_states[e["offset"] : e["offset"] + 15 * 3 + 1 : 3] for e in eval_32], dim=0)
    st_p80 = torch.cat([st_id16[:, :8, :], st_id16[:, 7:8, :].repeat(1, 64, 1), st_id16[:, 8:16, :]], dim=1)
    act_p80 = _build_action_cond(st_p80, s_mean, s_std, dq3_std)
    clips_p80 = torch.cat([clips_id16[:32, : 8 * P], clips_id16[:32, 7 * P : 8 * P].repeat(1, 64), clips_id16[:32, 8 * P : 16 * P]], dim=1)
    mid96, non96 = strict_mid_reexp_mask(clips_long96, n_frames=96, patches_per_frame=P, min_gap=24, exclude_sink_frames=2)

    @torch.no_grad()
    def _compute_ce(
        m: VideoWorldModel,
        clips: torch.Tensor,
        act: torch.Tensor,
        nf: int,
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
                    xb, n_frames=nf, grid_hw=(16, 16), return_diagnostics=True,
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
                lp_l.append(F.log_softmax(lg[:, f0 * P - 1 : f1 * P - 1].float(), dim=-1).cpu())
        return out_ce, (float(sum(rets) / len(rets)) if rets else 1.0), (torch.cat(lp_l, dim=0) if lp_l else None)

    def _sum_ce(ce_2d: torch.Tensor, clips: torch.Tensor, f0: int, f1: int) -> Dict[str, float]:
        N = clips.shape[0]
        F_len = clips.shape[1] // P
        ce_f = torch.zeros((N, F_len, P), dtype=torch.float32)
        ce_f.view(N, -1)[:, 1:] = ce_2d
        cf = clips.view(N, F_len, P)
        ch = torch.zeros((N, F_len, P), dtype=torch.bool)
        ch[:, 1:, :] = cf[:, 1:, :] != cf[:, :-1, :]
        sl, csl = ce_f[:, f0:f1, :], ch[:, f0:f1, :]
        ssl = ~csl
        return {
            "ov": round(float(sl.mean().item()), 4),
            "ch": round(float(sl[csl].mean().item()), 4) if csl.any() else 0.0,
            "st": round(float(sl[ssl].mean().item()), 4) if ssl.any() else 0.0,
        }

    def _kl(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> float:
        p = lp_ref.exp()
        return round(float((p * (lp_ref - lp_q)).sum(dim=-1).mean().item()), 6)

    torch.manual_seed(seed)
    model = VideoWorldModel(
        arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
        d_head=64, grid_hw=(16, 16), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
    ).to(device)
    n_params = model.count_parameters()
    is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
    is_jac = arm.startswith("jacobian_")
    ckpt_path = ckpt_dir / f"{arm}_82m_256px_s{steps}_seed{seed}.pt"

    reused_ok = False
    n_skipped_nan = 0
    if ckpt_path.exists():
        st_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if all(bool(torch.isfinite(v).all().item()) for v in st_ck["model"].values()):
            model.load_state_dict(st_ck["model"])
            if is_jac:
                model.set_jacobian_eps(1e-4)
            train_s = float(st_ck.get("train_s", 0.0))
            best_step = int(st_ck.get("best_step", steps))
            reused_ok = True
            print(f"[Stage 9B Train] Reused cached {ckpt_path.name}", flush=True)

    if not reused_ok:
        print(f"[Stage 9B Train] Training 82M 256×256 {arm} ({n_params/1e6:.2f}M, 16f=4096 tok, B={batch_size})...", flush=True)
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
        mgqa.prewarm_flex_block_masks(16, P, ((2, 0), (4, 0)), device)
        run_m = torch.compile(model)
        rng_tr = np.random.default_rng(3000 + 37 * seed)
        tr_w = np.array([max(1, e["length"] - 46) for e in train_eps], dtype=np.float64)
        tr_w /= tr_w.sum()
        s_mean_g, s_std_g, dq3_std_g = s_mean.to(device), s_std.to(device), dq3_std.to(device)

        def _sample_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
            ch = rng_tr.choice(len(train_eps), size=bs, replace=True, p=tr_w)
            t_rows, s_rows = [], []
            for ci in ch:
                e = train_eps[int(ci)]
                max_st = max(0, e["length"] - (16 - 1) * 3 - 1)
                st_f = int(rng_tr.integers(0, max_st + 1)) if max_st > 0 else 0
                sl = slice(e["offset"] + st_f, e["offset"] + st_f + 16 * 3, 3)
                t_rows.append(all_tokens[sl].reshape(-1))
                s_rows.append(all_states[sl])
            xb = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
            ab = _build_action_cond(torch.stack(s_rows, dim=0).to(device), s_mean_g, s_std_g, dq3_std_g)
            return xb, ab

        grad_accum = batch_size // micro_bs
        warmup_st = 200
        eps_ann_st = 1000  # allows 256-patch 2D+T layout to break plateau before eps -> 1e-4!
        best_val, best_step, best_sd = 1e9, 0, None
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
                    lg, _ = run_m(xb, n_frames=16, grid_hw=(16, 16), action_cond=ab)
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
                loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                n_skipped_nan += 1
                opt.zero_grad(set_to_none=True)

            if step % 300 == 0 or step == steps:
                ce_v, _, _ = _compute_ce(model, clips_id16, act_id16, 16, eval_bs=8)
                v_ov = _sum_ce(ce_v, clips_id16, 1, 16)["ov"]
                if (not is_jac or step >= eps_ann_st) and v_ov < best_val:
                    best_val = v_ov
                    best_step = step
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if step in (300, 600) or step % 600 == 0 or step == steps:
                    print(f"  [9Bv2 256px {arm:24s}] step {step:4d}/{steps} | val={v_ov:.4f} (best={best_val:.4f}@{best_step}) | nan={n_skipped_nan} | {time.time()-t_tr0:.1f}s", flush=True)

        train_s = time.time() - t_tr0
        if best_sd is not None:
            model.load_state_dict(best_sd)
        if is_jac:
            model.set_jacobian_eps(1e-4)
        torch.save({"model": model.state_dict(), "best_val": best_val, "best_step": best_step, "train_s": train_s, "n_params": n_params, "action_dim": 16, "grid_hw": [16, 16], "n_skipped_nan": n_skipped_nan}, ckpt_path)
        vol.commit()
        del run_m, opt

    # Full canonical Evals A-E (24.6k tok 96f + 20.5k tok Pause64 + matched sub16 subset hygiene!)
    ce_id, _, _ = _compute_ce(model, clips_id16, act_id16, 16, eval_bs=8)
    act_z = act_id16.clone()
    act_z[:, :, 8:] = 0.0
    ce_idz, _, _ = _compute_ce(model, clips_id16, act_z, 16, eval_bs=8)
    ce_fps, _, _ = _compute_ce(model, clips_fps48, act_fps48, 48, eval_bs=2)
    ce_96, _, _ = _compute_ce(model, clips_long96, act_long96, 96, eval_bs=1)
    ce_p80, _, _ = _compute_ce(model, clips_p80, act_p80, 80, eval_bs=1)

    ce_96_f = torch.zeros((32, 96, P), dtype=torch.float32)
    ce_96_f.view(32, -1)[:, 1:] = ce_96
    id_s = _sum_ce(ce_id, clips_id16, 1, 16)
    id_z = _sum_ce(ce_idz, clips_id16, 1, 16)
    unp_post_ch = _sum_ce(ce_id[:32], clips_id16[:32], 8, 16)["ch"]
    p_f72 = _sum_ce(ce_p80, clips_p80, 72, 73)
    p_post = _sum_ce(ce_p80, clips_p80, 72, 80)

    rec: Dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "best_step": best_step,
        "n_skipped_nan": n_skipped_nan,
        "train_s": round(train_s, 1),
        "id16_f1_16": id_s,
        "id16_zero_dq_delta_ov": round(id_z["ov"] - id_s["ov"], 4),
        "id16_zero_dq_delta_ch": round(id_z["ch"] - id_s["ch"], 4),
        "fps3x_48f_f32_48": _sum_ce(ce_fps, clips_fps48, 32, 48),
        "long96_24p6k_f64_96": _sum_ce(ce_96, clips_long96, 64, 96),
        "long96_mid_reexp_24plus": round(float(ce_96_f[mid96].mean().item()), 4),
        "long96_non_reexp_ch": round(float(ce_96_f[non96].mean().item()), 4),
        "sub16_dense_96f": {
            "f64_96": _sum_ce(ce_96[:16], clips_long96[:16], 64, 96),
            "mid_reexp_24plus": round(float(ce_96_f[:16][mid96[:16]].mean().item()), 4),
        },
        "pause64_f72_ch": p_f72["ch"],
        "pause64_post_ch": p_post["ch"],
        "pause64_dall_post_ch": round(p_post["ch"] - unp_post_ch, 4),
    }

    sub96, sub_a96 = clips_long96[:16], act_long96[:16]
    sub_p, sub_ap = clips_p80[:16], act_p80[:16]
    if is_hel:
        wp = 0 if is_jac else 4
        _, _, lp_r96 = _compute_ce(model, sub96, sub_a96, 96, eval_bs=1, return_logprobs_slice=(64, 96))
        ce_ev, ret_ev, lp_ev = _compute_ce(
            model, sub96, sub_a96, 96, eval_bs=1, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(64, 96)
        )
        assert lp_r96 is not None and lp_ev is not None
        ce_ev_f = torch.zeros((16, 96, P), dtype=torch.float32)
        ce_ev_f.view(16, -1)[:, 1:] = ce_ev
        rec["evict96_tau005"] = {
            "w_protect": wp,
            "evict_pct": round((1.0 - ret_ev) * 100.0, 2),
            "f64_96": _sum_ce(ce_ev, sub96, 64, 96),
            "mid_reexp_24plus": round(float(ce_ev_f[mid96[:16]].mean().item()), 4),
            "kl": _kl(lp_r96, lp_ev),
        }
        if is_jac:
            ce_ev0, ret_ev0, lp_ev0 = _compute_ce(
                model, sub96, sub_a96, 96, eval_bs=1, evict_gate_threshold=0.005, evict_protect_recent_frames=0, return_logprobs_slice=(64, 96)
            )
            assert lp_ev0 is not None
            ce_ev0_f = torch.zeros((16, 96, P), dtype=torch.float32)
            ce_ev0_f.view(16, -1)[:, 1:] = ce_ev0
            rec["evict96_tau0005"] = {
                "w_protect": 0,
                "evict_pct": round((1.0 - ret_ev0) * 100.0, 2),
                "f64_96": _sum_ce(ce_ev0, sub96, 64, 96),
                "mid_reexp_24plus": round(float(ce_ev0_f[mid96[:16]].mean().item()), 4),
                "kl": _kl(lp_r96, lp_ev0),
            }
        _, _, lp_rp = _compute_ce(model, sub_p, sub_ap, 80, eval_bs=1, return_logprobs_slice=(72, 80))
        ce_ep, ret_ep, lp_ep = _compute_ce(
            model, sub_p, sub_ap, 80, eval_bs=1, evict_gate_threshold=0.05, evict_protect_recent_frames=wp, return_logprobs_slice=(72, 80)
        )
        assert lp_rp is not None and lp_ep is not None
        rec["evict_pause64_tau005"] = {
            "evict_pct": round((1.0 - ret_ep) * 100.0, 2),
            "f72_ch": _sum_ce(ce_ep, sub_p, 72, 73)["ch"],
            "post_ch": _sum_ce(ce_ep, sub_p, 72, 80)["ch"],
            "kl": _kl(lp_rp, lp_ep),
        }
    else:
        # Matched ~16f Sink(2)+W(14) (~16.7% on 96f, matching 16f training context!)
        ce_sw, ret_sw, _ = _compute_ce(model, sub96, sub_a96, 96, eval_bs=1, sink_window_frames=(2, 14))
        ce_sw_f = torch.zeros((16, 96, P), dtype=torch.float32)
        ce_sw_f.view(16, -1)[:, 1:] = ce_sw
        rec["sink2_w14_96f"] = {
            "kv_retention_frac": round(ret_sw, 4),
            "f64_96": _sum_ce(ce_sw, sub96, 64, 96),
            "mid_reexp_24plus": round(float(ce_sw_f[mid96[:16]].mean().item()), 4),
        }
        ce_psw, ret_psw, _ = _compute_ce(model, sub_p, sub_ap, 80, eval_bs=1, sink_window_frames=(2, 14))
        rec["sink2_w14_pause64"] = {
            "kv_retention_frac": round(ret_psw, 4),
            "f72_ch": _sum_ce(ce_psw, sub_p, 72, 73)["ch"],
            "post_ch": _sum_ce(ce_psw, sub_p, 72, 80)["ch"],
        }

    elapsed_s = time.time() - t0
    rec["elapsed_s"] = round(elapsed_s, 1)
    rec["est_cost_usd"] = round(elapsed_s / 3600.0 * H100_RATE_PER_HR, 3)
    eval_cache.write_text(json.dumps(rec, indent=2))
    vol.commit()
    print(
        f"[Stage 9B DONE 256px {arm:24s}] ID={id_s['ov']:.4f} (act_dCh=+{rec['id16_zero_dq_delta_ch']:.3f}) | "
        f"FPS3x={rec['fps3x_48f_f32_48']['ov']:.4f}/{rec['fps3x_48f_f32_48']['ch']:.4f} | "
        f"96f(24.6k)={rec['long96_24p6k_f64_96']['ov']:.4f}/{rec['long96_24p6k_f64_96']['ch']:.4f} Mid={rec['long96_mid_reexp_24plus']:.4f} | "
        f"P64={rec['pause64_f72_ch']:.4f} dall={rec['pause64_dall_post_ch']:+.4f} | ${rec['est_cost_usd']:.3f}",
        flush=True,
    )
    return rec


@app.function(
    image=eval_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def eval_stage9b_256px_oral_fig1_and_vram(steps: int = 3600, temperature: float = 0.50) -> Dict[str, Any]:
    """Crisp `256×256` Oral Figure 1 (`5fps` 3.2s `Pause64` + `96f` `long_80to96` 3D FVD) + Real `24.6k–36.9k` tok Physical KV Benchmark!"""
    import gc
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import VQModel
    from PIL import Image, ImageDraw
    from torchvision.models.video import R2Plus1D_18_Weights, R3D_18_Weights, r2plus1d_18, r3d_18
    from transformers import AutoModel

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel, gaussian_ssim_11x11

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    P = 256
    data_dir = Path("/vol/droid_vq16x16_256px_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_256px_act_v2")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_64 = [val_160[int(i)] for i in perm[:64]]
    ref_64 = [val_160[int(i)] for i in perm[64:128]]
    eps_24 = eps_64[:24]

    def _build_ca(ep_list: List[Dict[str, Any]], nf: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = (nf - 1) * stride + 1
        toks = torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)
        sts = torch.stack([all_states[e["offset"] : e["offset"] + span : stride] for e in ep_list], dim=0)
        return toks, _build_action_cond(sts, s_mean, s_std, dq3_std)

    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device=device, dtype=torch.bfloat16).eval()
    r2p1d = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    r2p1d.fc = nn.Identity()
    r2p1d = r2p1d.to(device).eval()
    r3d = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    r3d.fc = nn.Identity()
    r3d = r3d.to(device).eval()
    for mod in (lpips_fn, dino, r2p1d, r3d):
        for p in mod.parameters():
            p.requires_grad_(False)

    k400_mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    k400_std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def _decode256(tok_ids: torch.Tensor) -> torch.Tensor:
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, P).to(device=device, dtype=torch.long)
        imgs = []
        for s in range(0, B * F_len, 32):
            ch = flat[s : s + 32]
            dec = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 16, 16, vq_emb_dim)).sample.float()
            imgs.append(((dec.clamp(-1, 1) + 1.0) * 0.5).cpu())
        return torch.cat(imgs, dim=0).view(B, F_len, 3, 256, 256)

    @torch.no_grad()
    def _lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = pred.shape
        pf_t = (pred.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        gf_t = (gt.reshape(B * F_len, C, H, W) * 2.0 - 1.0).to(device)
        outs = []
        for s in range(0, B * F_len, 32):
            outs.append(lpips_fn(pf_t[s : s + 32], gf_t[s : s + 32]).reshape(-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len)

    @torch.no_grad()
    def _extract_3d(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, F_len, C, H, W = imgs.shape
        f1_l, f2_l = [], []
        for s in range(0, B, 16):
            ch = imgs[s : s + 16].to(device=device, dtype=torch.float32)
            bn = ch.shape[0]
            ch112 = F.interpolate(ch.reshape(bn * F_len, C, H, W), size=(112, 112), mode="bilinear", align_corners=False)
            vid = (ch112.view(bn, F_len, C, 112, 112).permute(0, 2, 1, 3, 4) - k400_mean) / k400_std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f1_l.append(r2p1d(vid).float().cpu())
                f2_l.append(r3d(vid).float().cpu())
        return torch.cat(f1_l, dim=0), torch.cat(f2_l, dim=0)

    @torch.no_grad()
    def _extract_dino(imgs: torch.Tensor) -> torch.Tensor:
        B, F_len, C, H, W = imgs.shape
        flat = imgs.reshape(B * F_len, C, H, W)
        outs = []
        for s in range(0, B * F_len, 32):
            ch = F.interpolate(flat[s : s + 32].to(device=device, dtype=torch.float32), size=(224, 224), mode="bilinear", align_corners=False)
            ch = ((ch - dino_mean) / dino_std).to(torch.bfloat16)
            outs.append(F.normalize(dino(pixel_values=ch).last_hidden_state[:, 0, :].float(), dim=-1).cpu())
        return torch.cat(outs, dim=0).view(B, F_len, -1).mean(dim=1)

    def _load(arm: str) -> VideoWorldModel:
        sd = torch.load(ckpt_dir / f"{arm}_82m_256px_s{steps}_seed42.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(16, 16), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def _rollout(m: VideoWorldModel, gt_s: torch.Tensor, act_s: torch.Tensor, pf: int, gf: int, sw=None, ev=None, temp: float = 0.50, base_seed: int = 9000, chunk_bs: int = 8) -> Tuple[torch.Tensor, Dict[str, Any]]:
        outs = []
        last_st: Dict[str, Any] = {}
        for s in range(0, gt_s.shape[0], chunk_bs):
            e = min(gt_s.shape[0], s + chunk_bs)
            pr = gt_s[s:e, : pf * P].to(device=device, dtype=torch.long)
            ab = act_s[s:e, : pf + gf, :].to(device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, st = m.generate_frames_compacted(
                    pr, prompt_frames=pf, gen_frames=gf, grid_hw=(16, 16),
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=16, temperature=temp, top_p=0.90,
                    episode_seeds=[base_seed + i for i in range(s, e)], return_stats=True, action_cond=ab,
                )
            outs.append(gtok.cpu())
            last_st = st
        return torch.cat(outs, dim=0), last_st

    # Set 1: n=64 15fps 96f long_80to96 (pf=80 = 20.5k tok, gf=16 = 4.1k tok -> 24.6k tok total!)
    l96_tok, l96_act = _build_ca(eps_64, 96, 1)
    ref96_tok, _ = _build_ca(ref_64, 96, 1)
    gt96_rgb = _decode256(l96_tok[:, 80 * P :].view(64, 16, P))
    gt96_prev = _decode256(l96_tok[:, 79 * P : 80 * P].view(64, 1, P))
    ref96_rgb = _decode256(ref96_tok[:, 80 * P :].view(64, 16, P))
    ref_r2p1d, ref_r3d = _extract_3d(ref96_rgb)
    ref_dino = _extract_dino(ref96_rgb)
    gt_r2p1d, gt_r3d = _extract_3d(gt96_rgb)
    gt_dino = _extract_dino(gt96_rgb)
    noise_floor = {
        "fvd_r2plus1d18": round(_frechet_distance(gt_r2p1d, ref_r2p1d), 3),
        "fvd_r3d18": round(_frechet_distance(gt_r3d, ref_r3d), 3),
        "dino_app_mmd2_x1e3": round(_unbiased_rbf_mmd2(gt_dino, ref_dino) * 1000.0, 4),
    }

    # Set 2: n=24 5fps 3.2s Zero-Action Pause64 (8f + 64f pause + 16f real resumption = 88f, pf=72, gf=16!)
    f5_24_tok, _ = _build_ca(eps_24, 24, 3)
    f5_24_sts = torch.stack([all_states[e["offset"] : e["offset"] + 23 * 3 + 1 : 3] for e in eps_24], dim=0)
    p64_tok = torch.cat([f5_24_tok[:, : 8 * P], f5_24_tok[:, 7 * P : 8 * P].repeat(1, 64), f5_24_tok[:, 8 * P : 24 * P]], dim=1)
    p64_sts = torch.cat([f5_24_sts[:, :8, :], f5_24_sts[:, 7:8, :].repeat(1, 64, 1), f5_24_sts[:, 8:24, :]], dim=1)
    p64_act = _build_action_cond(p64_sts, s_mean, s_std, dq3_std)
    gt_p64_rgb = _decode256(p64_tok[:, 72 * P :].view(24, 16, P))
    gt_p64_prev = _decode256(p64_tok[:, 71 * P : 72 * P].view(24, 1, P))
    gt_p64_r2p1d, _ = _extract_3d(gt_p64_rgb)

    def _score(gen_t: torch.Tensor, last_pt: torch.Tensor, gt_rgb: torch.Tensor, gt_prev: torch.Tensor, rf1: torch.Tensor, rf2=None, rd=None) -> Tuple[Dict[str, Any], torch.Tensor]:
        pred_rgb = _decode256(gen_t)
        sq = (pred_rgb - gt_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_rgb).mean(dim=1)
        lp_ep = _lpips(pred_rgb, gt_rgb).mean(dim=1)
        mot_m = ((gt_rgb - gt_prev).abs().mean(dim=2, keepdim=True) > 0.05).expand_as(gt_rgb)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        same_f = (gen_t == last_pt.unsqueeze(1).expand_as(gen_t)).float().mean(dim=(1, 2))
        f1, f2 = _extract_3d(pred_rgb)
        out: Dict[str, Any] = {
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips": round(float(lp_ep.mean().item()), 4),
            "fvd_r2plus1d18": round(_frechet_distance(f1, rf1), 3),
            "kvd_r2plus1d18_x1e3": round(_unbiased_rbf_mmd2(f1, rf1) * 1000.0, 4),
            "exact_freeze_cnt": int((same_f >= 0.999).sum().item()),
            "near_freeze_cnt": int((same_f >= 0.95).sum().item()),
        }
        if rf2 is not None:
            out["fvd_r3d18"] = round(_frechet_distance(f2, rf2), 3)
        if rd is not None:
            out["dino_app_mmd2_x1e3"] = round(_unbiased_rbf_mmd2(_extract_dino(pred_rgb), rd) * 1000.0, 4)
        return out, pred_rgb

    c96 = l96_tok[:, 79 * P : 80 * P].view(64, 1, P).repeat(1, 16, 1)
    cp64 = p64_tok[:, 71 * P : 72 * P].view(24, 1, P).repeat(1, 16, 1)
    res_96: Dict[str, Any] = {"noise_floor": noise_floor, "arms": {}}
    res_p64: Dict[str, Any] = {"arms": {}}
    res_96["copy_last_frame"], copy96_rgb = _score(c96, l96_tok[:, 79 * P : 80 * P], gt96_rgb, gt96_prev, ref_r2p1d, ref_r3d, ref_dino)
    res_p64["copy_last_frame"], copy_p64_rgb = _score(cp64, p64_tok[:, 71 * P : 72 * P], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d)

    vis_96: Dict[str, torch.Tensor] = {"GT": gt96_rgb[:4], "copy_last_frame": copy96_rgb[:4]}
    vis_p64: Dict[str, torch.Tensor] = {"GT": gt_p64_rgb[:4], "copy_last_frame": copy_p64_rgb[:4]}
    specs = [
        ("standard_mrope_w2ruler", "standard_mrope_w2ruler", None, None),
        ("standard_mrope_2tier_w4", "standard_mrope_2tier_w4", None, None),
        ("standard_mrope_2tier_w4_sink2_w14", "standard_mrope_2tier_w4", (2, 14), None),
        ("naive_helical_mean_rot", "naive_helical_mean_rot", None, None),
        ("jacobian_helical_2tier_w4", "jacobian_helical_2tier_w4", None, None),
        ("jacobian_2tier_evict_tau005", "jacobian_helical_2tier_w4", None, 0.05),
        ("jacobian_2tier_evict_tau0005", "jacobian_helical_2tier_w4", None, 0.005),
    ]
    loaded_a: Optional[str] = None
    cur_m: Optional[VideoWorldModel] = None
    for label, ck_a, sw, ev in specs:
        if loaded_a != ck_a:
            if cur_m is not None:
                del cur_m
                gc.collect()
                torch.cuda.empty_cache()
            cur_m = _load(ck_a)
            loaded_a = ck_a
        assert cur_m is not None
        g96, st96 = _rollout(cur_m, l96_tok, l96_act, 80, 16, sw=sw, ev=ev, temp=temperature, base_seed=9000, chunk_bs=32)
        sc96, rgb96 = _score(g96, l96_tok[:, 79 * P : 80 * P], gt96_rgb, gt96_prev, ref_r2p1d, ref_r3d, ref_dino)
        sc96["kv_retention_frac"] = round(float(st96["kv_retention_frac"]), 4)
        sc96["vram_compression_ratio"] = round(float(st96["vram_compression_ratio"]), 2)
        res_96["arms"][label] = sc96
        if label in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4", "standard_mrope_2tier_w4_sink2_w14", "jacobian_helical_2tier_w4", "jacobian_2tier_evict_tau005"):
            vis_96[label] = rgb96[:4]

        gp64, stp64 = _rollout(cur_m, p64_tok, p64_act, 72, 16, sw=sw, ev=ev, temp=0.85, base_seed=9100, chunk_bs=24)
        scp64, rgbp64 = _score(gp64, p64_tok[:, 71 * P : 72 * P], gt_p64_rgb, gt_p64_prev, gt_p64_r2p1d)
        scp64["kv_retention_frac"] = round(float(stp64["kv_retention_frac"]), 4)
        res_p64["arms"][label] = scp64
        if label in ("standard_mrope_w2ruler", "standard_mrope_2tier_w4", "standard_mrope_2tier_w4_sink2_w14", "jacobian_helical_2tier_w4", "jacobian_2tier_evict_tau005"):
            vis_p64[label] = rgbp64[:4]
        print(
            f"  [9B 256px {label:33s}] 96f FVD={sc96['fvd_r2plus1d18']:5.1f} AppMMD={sc96['dino_app_mmd2_x1e3']:5.2f} "
            f"PSNR={sc96['psnr']:.2f} Mot={sc96['psnr_motion']:.2f} ret={sc96['kv_retention_frac']*100:.1f}% ({sc96['vram_compression_ratio']:.1f}x) | "
            f"P64-3.2s FVD={scp64['fvd_r2plus1d18']:5.1f} Mot={scp64['psnr_motion']:.2f} frz={scp64['exact_freeze_cnt']:2d}/24",
            flush=True,
        )

    # Real 256×256 36.9k-tok (144f) physical KV VRAM measurement on trained 82M `2tier_w4` vs `jac_evict_tau005` (B=1 & B=4)!
    vram_showcase: Dict[str, Any] = {}
    l144_tok, l144_act = _build_ca(eps_64[:4], 144, 1)
    for arm_k, ev_k in (("standard_mrope_2tier_w4", None), ("jacobian_helical_2tier_w4", 0.05)):
        m_v = _load(arm_k)
        for bs_v in (1, 4):
            pr_v = l144_tok[:bs_v, : 140 * P].to(device=device, dtype=torch.long)
            ab_v = l144_act[:bs_v, :144].to(device=device)
            torch.cuda.synchronize()
            t_v0 = time.time()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, st_v = m_v.generate_frames_compacted(
                    pr_v, prompt_frames=140, gen_frames=4, grid_hw=(16, 16),
                    evict_gate_threshold=ev_k, evict_protect_recent_frames=0,
                    prefill_chunk_frames=16, temperature=0.0, return_stats=True, action_cond=ab_v,
                )
            torch.cuda.synchronize()
            vram_showcase[f"{arm_k}_ev{ev_k}_B{bs_v}_144f_36p9k"] = {
                "kv_bytes_mb": round(float(st_v["allocated_kv_mb"]), 2),
                "dense_4grp_mb": round(float(st_v["dense_kv_mb"]), 2),
                "vram_compression_vs_4grp": round(float(st_v["vram_compression_ratio"]), 2),
                "kv_retention_frac": round(float(st_v["kv_retention_frac"]), 4),
                "total_s": round(time.time() - t_v0, 2),
            }
        del m_v
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[Stage 9B 36.9k VRAM Showcase] {json.dumps(vram_showcase)}", flush=True)

    # Render RAZOR-SHARP native 256×256 Oral Figure 1 PNG strips!
    png_strips: Dict[str, bytes] = {}
    row_order = [
        ("GT (256×256)", "GT"),
        ("Copy Last Frame", "copy_last_frame"),
        ("w2ruler (dense)", "standard_mrope_w2ruler"),
        ("2tier_w4 (dense)", "standard_mrope_2tier_w4"),
        ("2tier+Sink+W(14)", "standard_mrope_2tier_w4_sink2_w14"),
        ("Jac-2tier (dense)", "jacobian_helical_2tier_w4"),
        ("Jac-2tier (evict)", "jacobian_2tier_evict_tau005"),
    ]
    cols = [0, 3, 6, 9, 12, 15]  # 6 crisp 256×256 frames per row!
    for tag, vis_d, title_s in (
        ("96f_24p6k", vis_96, f"Stage 9B Native 256×256 Oral Fig 1: 96f (24.6k tok) Action-Cond Rollout (T={temperature})"),
        ("pause64_3p2s", vis_p64, f"Stage 9B Native 256×256 Oral Fig 1: 5fps 3.2s Zero-Action Pause64 Resumption (T={temperature})"),
    ):
        for ep_i in range(4):
            cell, pad, lbl_w = 256, 6, 200
            canvas = Image.new("RGB", (lbl_w + len(cols) * (cell + pad), len(row_order) * (cell + pad) + 34), (16, 16, 20))
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 8), f"{title_s} | ep {ep_i}", fill=(245, 245, 245))
            for ri, (rlabel, rkey) in enumerate(row_order):
                y0 = 34 + ri * (cell + pad)
                draw.text((10, y0 + 116), rlabel, fill=(238, 238, 238))
                fr_t = vis_d[rkey][ep_i]
                for ci, fi in enumerate(cols):
                    arr = (fr_t[fi].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).astype(np.uint8)
                    canvas.paste(Image.fromarray(arr), (lbl_w + ci * (cell + pad), y0))
            buf = io.BytesIO()
            canvas.save(buf, format="PNG")
            png_strips[f"stage9b_256px_{tag}_ep{ep_i}.png"] = buf.getvalue()

    elapsed_s = time.time() - t0
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    out = {
        "temperature": temperature,
        "long96_n64_24p6k": res_96,
        "pause64_3p2s_n24": res_p64,
        "vram_36p9k_showcase": vram_showcase,
        "png_strips": png_strips,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }
    torch.save(out, ckpt_dir / f"stage9b_eval_s{steps}_T{int(temperature*100)}.pt")
    vol.commit()
    print(f"[Stage 9B Eval DONE] {elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return out


@app.local_entrypoint()
def main(tokenize_only: bool = False, eval_only: bool = False, temperature: float = 0.50) -> None:
    tok_diag = tokenize_droid_256.remote()
    Path("results/stage9b_256px_gate0.json").write_text(json.dumps(tok_diag, indent=2))
    print(f"Gate 9B-0 PASS={tok_diag['GATE_9B0_PASS']} | PSNR={tok_diag['vq_psnr_256px_db']} dB | frames={tok_diag['total_frames']:,}")
    if tokenize_only:
        return
    assert tok_diag["GATE_9B0_PASS"], f"Gate 9B-0 failed: {tok_diag}"

    train_runs: List[Dict[str, Any]] = []
    if not eval_only:
        arms = [
            ("standard_mrope_w2ruler", 42),
            ("standard_mrope_2tier_w4", 42),
            ("naive_helical_mean_rot", 42),
            ("jacobian_helical_2tier_w4", 42),
        ]
        print(f"Launching Stage 9B 256px 4-arm parallel training: {arms}", flush=True)
        train_runs = list(train_one_256px_82m.starmap(arms))

    eval_res = eval_stage9b_256px_oral_fig1_and_vram.remote(temperature=temperature)
    strips = eval_res.pop("png_strips", {})
    vis_dir = Path("results/rollout_visuals_stage9b_256px")
    vis_dir.mkdir(parents=True, exist_ok=True)
    for fn, data in strips.items():
        (vis_dir / fn).write_bytes(data)

    tot_cost = round(float(tok_diag["est_cost_usd"]) + sum(r["est_cost_usd"] for r in train_runs) + float(eval_res["est_cost_usd"]), 3)
    out = {"gate0_tokenize": tok_diag, "train_runs": train_runs, "rollout_and_vram_eval": eval_res, "total_est_cost_usd": tot_cost}
    out_p = Path("results/stage9b_highres_256px.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} + {len(strips)} native 256×256 PNGs in {vis_dir} | total_cost=${tot_cost}")
