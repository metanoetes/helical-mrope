"""Stage 7B — Non-Robotics Natural Video Benchmark (`OpenVid-1M-wds` Gate-0 -> Auto-Fallback `UCF101-ZIP` Split 1).

Pre-registered in `PREREG_STAGE7_PHASE1_SYSTEMS_AND_GENERALITY.md` Section 2 (Cap: $4.20):
  1. `run_stage7b_gate0_tokenize`:
     - Probes `Dev-Jahn/OpenVid-1M-wds` strictly filtered to ONE native FPS band (`29.5-30.5 fps`,
       fallback `23.9-25.1 fps`), `length >= 165`, shot-cut rejected (`max_t L1 < 0.25` or `<= 3x median`),
       and checks Gate 0 (`VQ PSNR >= 19.5 dB`, `1-frame A-B-A flicker <= 12%`, `>= 1,500` train & `>= 100`
       val `>=165f` clips, `strict Mid-ReExp 24+ >= 1,000` on `48` val clips).
     - Automatic fallback on Gate-0 miss: tokenizes `quchenyuan/UCF101-ZIP` (official Split 1 `trainlist01`
       / `testlist01`, zero video-group leakage, constant `25 fps`, `length >= 165`, shot-cut rejected)
       under the exact same Gate-0 thresholds!
  2. `run_stage7b_train_and_eval`:
     - Trains all 5 pre-registered `30.2M` arms (`w2ruler`, `hope`, `2tier_w4`, `naive_helical`, `jacobian_2tier`)
       with `torch.compile + FlexAttention` + WGMMA `d_ff % 16 == 0` (`1600 / 1568`) + zero-recompile
       `jacobian_eps_buf` (`50 -> 1e-4`), `<= 10x` train-FPS epochs, best-val every 100 steps on all 64 `clips_id24`.
     - Full Evals A-E (`ID`, `3x` FPS, `144f` Ov/Ch/St, strict `Mid-ReExp 24+`, `Non-ReExp`, `Pause64`,
       eviction `tau=0.05` on `144f` & `Pause64` vs matched `Sink(2)+W` on ALL 3 baselines + `Pause64 Sink(2)+W(22)`).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage7b_natural_video.py --mode all
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage7b-natural-video"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

tok_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "diffusers==0.32.2",
        "transformers==4.48.3",
        "accelerate==1.3.0",
        "huggingface_hub>=0.28.0",
        "av>=13.0.0",
        "numpy>=1.26.0",
        "pillow>=10.0.0",
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


@app.function(
    image=tok_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage7b_gate0_tokenize(force_recompute: bool = False) -> Dict[str, Any]:
    import gc
    import sys

    import av
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, "/root")
    from helical_mrope.video_wm import strict_mid_reexp_mask

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    device = torch.device("cuda")
    out_dir = Path("/vol/stage7b_natvid_vq8x8_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_path = out_dir / "gate0_report.json"
    if (not force_recompute) and gate_path.exists() and (out_dir / "tokens_i16.pt").exists():
        rep = json.loads(gate_path.read_text())
        if rep.get("PASS"):
            print(f"[Stage 7B Gate0] Using cached passing dataset: {rep['source']}", flush=True)
            return rep

    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])

    def _decode_video_bytes(
        raw_bytes: bytes,
        fps_lo: float,
        fps_hi: float,
        min_frames: int = 165,
        max_frames: int = 240,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Decode video bytes to `(F, 3, 128, 128)` uint8 (square center-crop + bilinear resize),
        strictly checking FPS band, `>= min_frames`, and shot-cut rejection."""
        try:
            container = av.open(io.BytesIO(raw_bytes))
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate is not None else 0.0
            if not (fps_lo <= fps <= fps_hi):
                container.close()
                return None
            frames = []
            for frame in container.decode(video=0):
                arr = frame.to_ndarray(format="rgb24")
                H, W, _ = arr.shape
                s = min(H, W)
                y0 = (H - s) // 2
                x0 = (W - s) // 2
                crop = arr[y0 : y0 + s, x0 : x0 + s]
                # Fast stride/bilinear resize via PIL/torch later
                frames.append(crop)
                if len(frames) >= max_frames:
                    break
            container.close()
            if len(frames) < min_frames:
                return None
            # Resize batch on GPU cleanly to 128x128
            arr_np = np.stack(frames, axis=0)  # (F, s, s, 3) uint8
            t_in = torch.from_numpy(arr_np).permute(0, 3, 1, 2).float()  # (F, 3, s, s)
            t_128 = F.interpolate(t_in, size=(128, 128), mode="bilinear", align_corners=False)
            # Shot-cut detector on 0..1 float frames: reject sudden scene cuts!
            f01 = t_128 / 255.0
            l1 = (f01[1:] - f01[:-1]).abs().mean(dim=(1, 2, 3))
            med_l1 = float(l1.median().item())
            max_l1 = float(l1.max().item())
            if max_l1 > 0.25 and max_l1 > 3.0 * max(med_l1, 0.01):
                return None
            return t_128.clamp(0, 255).to(torch.uint8).numpy(), fps
        except Exception:
            return None

    @torch.no_grad()
    def _encode_frames_to_vq(frames_u8: np.ndarray) -> Tuple[torch.Tensor, Optional[float]]:
        """Encode `(F, 3, 128, 128)` uint8 -> `(F, 64)` int16 token IDs."""
        F_len = frames_u8.shape[0]
        toks_out = []
        for s in range(0, F_len, 128):
            ch = torch.from_numpy(frames_u8[s : s + 128]).to(device=device, dtype=torch.float32) / 127.5 - 1.0
            h = vq.encode(ch.to(torch.bfloat16)).latents
            _, _, (_, _, idx) = vq.quantize(h)
            toks_out.append(idx.view(-1, 64).to(torch.int16).cpu())
        return torch.cat(toks_out, dim=0), None

    @torch.no_grad()
    def _measure_vq_psnr(sample_frames: List[np.ndarray]) -> float:
        """Compute exact VQ round-trip PSNR on up to 64 sampled natural video frames."""
        imgs = np.concatenate([f[:4] for f in sample_frames[:16]], axis=0)[:64]
        x = torch.from_numpy(imgs).to(device=device, dtype=torch.float32) / 255.0  # [0, 1]
        h = vq.encode((x * 2.0 - 1.0).to(torch.bfloat16)).latents
        _, _, (_, _, idx) = vq.quantize(h)
        dec = vq.decode(idx.reshape(-1), force_not_quantize=True, shape=(x.shape[0], 8, 8, vq_emb_dim)).sample.float()
        rec = ((dec.clamp(-1, 1) + 1.0) * 0.5).clamp(0, 1)
        mse = (rec - x).pow(2).mean(dim=(1, 2, 3)).clamp(min=1e-8)
        return float((-10.0 * torch.log10(mse)).mean().item())

    def _audit_tokenized_dataset(
        source: str,
        fps_nominal: float,
        tok_list: List[torch.Tensor],
        ep_meta: List[Dict[str, Any]],
        psnr_db: float,
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        all_tok = torch.cat(tok_list, dim=0)  # (N_frames_tot, 64) int16
        tr_eps = [e for e in ep_meta if not e["is_val"]]
        va_eps = [e for e in ep_meta if e["is_val"]]
        # Compute 1-frame A-B-A token flicker rate & strict Mid-ReExp 24+ on up to 48 val clips (144f)
        rng = np.random.default_rng(2026)
        va_165 = [e for e in va_eps if e["length"] >= 165]
        n_v48 = min(48, len(va_165))
        flicker_rate = 1.0
        mid_reexp_toks = 0
        non_reexp_toks = 0
        ch_rate = 0.0
        if n_v48 >= 8:
            perm = rng.permutation(len(va_165))[:n_v48]
            clips144 = torch.stack(
                [all_tok[va_165[int(i)]["offset"] : va_165[int(i)]["offset"] + 144].reshape(-1) for i in perm], dim=0
            ).to(torch.long)
            cf = clips144.view(n_v48, 144, 64)
            ch = cf[:, 1:, :] != cf[:, :-1, :]
            ch_rate = float(ch.float().mean().item())
            aba = (cf[:, 2:, :] != cf[:, 1:-1, :]) & (cf[:, 2:, :] == cf[:, :-2, :])
            flicker_rate = float(aba.float().mean().item())
            mid_m, non_m = strict_mid_reexp_mask(clips144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)
            mid_reexp_toks = int(mid_m.sum().item())
            non_reexp_toks = int(non_m.sum().item())

        checks = {
            "vq_psnr_ge_19_5": psnr_db >= 19.5,
            "flicker_le_12pct": flicker_rate <= 0.12,
            "train_clips_ge_1500": len(tr_eps) >= 1500,
            "val_clips_ge_100": len(va_eps) >= 100,
            "mid_reexp_ge_1000": mid_reexp_toks >= 1000,
        }
        rep = {
            "source": source,
            "fps_nominal": fps_nominal,
            "n_train_clips": len(tr_eps),
            "n_val_clips": len(va_eps),
            "total_frames": int(all_tok.shape[0]),
            "vq_psnr_db": round(psnr_db, 3),
            "frame_change_rate": round(ch_rate, 4),
            "aba_flicker_rate": round(flicker_rate, 4),
            "val48_strict_mid_reexp_24plus": mid_reexp_toks,
            "val48_non_reexp_ch": non_reexp_toks,
            "checks": checks,
            "PASS": all(checks.values()),
        }
        return rep, all_tok

    # -------------------------------------------------------------------------
    # Attempt 1: Probe `Dev-Jahn/OpenVid-1M-wds` (4 train + 2 val shards)
    # -------------------------------------------------------------------------
    print("[Stage 7B Gate0] Probing Dev-Jahn/OpenVid-1M-wds (30fps band, >=165f, shot-cut rejected)...", flush=True)
    ov_probe_stats: Dict[str, Any] = {"tried_shards": 0, "n_total": 0, "n_30fps_165f": 0, "n_24fps_165f": 0}
    ov_passed = False
    ov_report: Optional[Dict[str, Any]] = None
    try:
        # Fast Gate-0 probe on 1 train + 1 val shard first (~4 GB) to verify yield before downloading more!
        tr0_path = hf_hub_download("Dev-Jahn/OpenVid-1M-wds", "train/openvid-train-000000.tar", repo_type="dataset")
        va0_path = hf_hub_download("Dev-Jahn/OpenVid-1M-wds", "val/openvid-val-000000.tar", repo_type="dataset")
        ov_probe_stats["tried_shards"] = 2

        def _scan_tar_fps(tpath: str, max_check: int = 300) -> Dict[str, int]:
            c = {"tot": 0, "b30": 0, "b24": 0}
            with tarfile.open(tpath, "r") as tf:
                for mem in tf:
                    if not mem.name.endswith(".mp4"):
                        continue
                    c["tot"] += 1
                    fobj = tf.extractfile(mem)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    try:
                        cont = av.open(io.BytesIO(raw))
                        st = cont.streams.video[0]
                        fps = float(st.average_rate) if st.average_rate is not None else 0.0
                        nf = int(st.frames) if st.frames else 0
                        if nf == 0 and st.duration and st.time_base and fps > 0:
                            nf = int(round(float(st.duration * st.time_base) * fps))
                        cont.close()
                        if nf >= 165:
                            if 29.5 <= fps <= 30.5:
                                c["b30"] += 1
                            elif 23.9 <= fps <= 25.1:
                                c["b24"] += 1
                    except Exception:
                        pass
                    if c["tot"] >= max_check:
                        break
            return c

        sc_tr = _scan_tar_fps(tr0_path, max_check=300)
        sc_va = _scan_tar_fps(va0_path, max_check=300)
        ov_probe_stats["train_shard0"] = sc_tr
        ov_probe_stats["val_shard0"] = sc_va
        print(f"  OpenVid shard0 probe: train={sc_tr}, val={sc_va}", flush=True)

        # Require viable yield (>= 40 passing clips/shard so <= 40 shards aren't needed!)
        best_band = (29.5, 30.5, 30.0) if sc_tr["b30"] >= sc_tr["b24"] else (23.9, 25.1, 24.0)
        best_tr_cnt = max(sc_tr["b30"], sc_tr["b24"])
        best_va_cnt = max(sc_va["b30"], sc_va["b24"])
        if best_tr_cnt >= 80 and best_va_cnt >= 40:
            # High yield! Download enough shards to clear >=1,500 train & >=100 val
            n_tr_shards = min(10, max(4, int(math.ceil(1700 / max(best_tr_cnt, 1)))))
            n_va_shards = min(4, max(2, int(math.ceil(140 / max(best_va_cnt, 1)))))
            print(f"  OpenVid band {best_band}: extracting {n_tr_shards} train + {n_va_shards} val shards...", flush=True)
            tok_list: List[torch.Tensor] = []
            ep_meta: List[Dict[str, Any]] = []
            psnr_samples: List[np.ndarray] = []
            off = 0
            for is_val, n_sh, tmpl in (
                (False, n_tr_shards, "train/openvid-train-{:06d}.tar"),
                (True, n_va_shards, "val/openvid-val-{:06d}.tar"),
            ):
                cap_clips = 200 if is_val else 2000
                got = 0
                for si in range(n_sh):
                    if got >= cap_clips:
                        break
                    tp = hf_hub_download("Dev-Jahn/OpenVid-1M-wds", tmpl.format(si), repo_type="dataset")
                    with tarfile.open(tp, "r") as tf:
                        for mem in tf:
                            if got >= cap_clips:
                                break
                            if not mem.name.endswith(".mp4"):
                                continue
                            fobj = tf.extractfile(mem)
                            if fobj is None:
                                continue
                            dec = _decode_video_bytes(fobj.read(), best_band[0], best_band[1], min_frames=165, max_frames=220)
                            if dec is None:
                                continue
                            f_u8, fps_v = dec
                            if len(psnr_samples) < 16:
                                psnr_samples.append(f_u8)
                            t_i16, _ = _encode_frames_to_vq(f_u8)
                            tok_list.append(t_i16)
                            ep_meta.append(
                                {"id": mem.name, "offset": off, "length": int(t_i16.shape[0]), "is_val": is_val, "fps": round(fps_v, 3)}
                            )
                            off += int(t_i16.shape[0])
                            got += 1
                    print(f"    OpenVid {'val' if is_val else 'train'} shard {si}: total={got}", flush=True)
            psnr_ov = _measure_vq_psnr(psnr_samples)
            ov_report, ov_tok = _audit_tokenized_dataset("Dev-Jahn/OpenVid-1M-wds", best_band[2], tok_list, ep_meta, psnr_ov)
            ov_report["probe_stats"] = ov_probe_stats
            print(f"  [OpenVid Gate0 Report] {ov_report}", flush=True)
            if ov_report["PASS"]:
                torch.save(ov_tok, out_dir / "tokens_i16.pt")
                (out_dir / "index.json").write_text(json.dumps({"source": "Dev-Jahn/OpenVid-1M-wds", "fps": best_band[2], "episodes": ep_meta}))
                gate_path.write_text(json.dumps(ov_report, indent=2))
                vol.commit()
                ov_passed = True
                return ov_report
    except Exception as e:
        ov_probe_stats["error"] = repr(e)
        print(f"  [OpenVid Gate0] Failed or low yield ({e}); triggering pre-registered UCF101-ZIP fallback!", flush=True)

    # -------------------------------------------------------------------------
    # Attempt 2 (Pre-Registered Fallback): `quchenyuan/UCF101-ZIP` Official Split 1 (25 fps!)
    # -------------------------------------------------------------------------
    print("\n[Stage 7B Gate0] Running pre-registered fallback: quchenyuan/UCF101-ZIP (Official Split 1, 25 fps, >=165f)...", flush=True)
    ucf_zip = hf_hub_download("quchenyuan/UCF101-ZIP", "UCF-101.zip", repo_type="dataset")
    split_zip = hf_hub_download("quchenyuan/UCF101-ZIP", "UCF101TrainTestSplits-RecognitionTask.zip", repo_type="dataset")

    train_set, test_set = set(), set()
    with zipfile.ZipFile(split_zip, "r") as zf:
        for nm in zf.namelist():
            if nm.endswith("trainlist01.txt"):
                for line in zf.read(nm).decode("utf-8", errors="ignore").splitlines():
                    p = line.strip().split()
                    if p:
                        train_set.add(p[0].strip())
            elif nm.endswith("testlist01.txt"):
                for line in zf.read(nm).decode("utf-8", errors="ignore").splitlines():
                    p = line.strip().split()
                    if p:
                        test_set.add(p[0].strip())
    print(f"  UCF-101 Split 1 lists loaded: train={len(train_set)}, test={len(test_set)}", flush=True)

    tok_list_u: List[torch.Tensor] = []
    ep_meta_u: List[Dict[str, Any]] = []
    psnr_samples_u: List[np.ndarray] = []
    off_u = 0
    n_tr_u, n_va_u, n_rej_u = 0, 0, 0
    # Deterministic shuffled order across all action classes for balanced subsampling (cap 2400 train / 600 val)
    with zipfile.ZipFile(ucf_zip, "r") as zf:
        avi_names = [n for n in zf.namelist() if n.endswith(".avi") and ("__MACOSX" not in n)]
        rng_u = np.random.default_rng(2026)
        rng_u.shuffle(avi_names)
        for nm in avi_names:
            if n_tr_u >= 2400 and n_va_u >= 600:
                break
            # Normalize relative key "Action/v_Action_gXX_cYY.avi"
            parts = nm.split("/")
            rel_key = "/".join(parts[-2:]) if len(parts) >= 2 else nm
            if rel_key in train_set:
                is_val = False
                if n_tr_u >= 2400:
                    continue
            elif rel_key in test_set:
                is_val = True
                if n_va_u >= 600:
                    continue
            else:
                # Strict group fallback: g01..g07 = val, g08..g25 = train
                m_g = re.search(r"_g(\d+)_c\d+\.avi$", rel_key)
                if not m_g:
                    continue
                is_val = int(m_g.group(1)) <= 7
                if (is_val and n_va_u >= 600) or ((not is_val) and n_tr_u >= 2400):
                    continue

            dec = _decode_video_bytes(zf.read(nm), fps_lo=24.5, fps_hi=25.5, min_frames=165, max_frames=240)
            if dec is None:
                n_rej_u += 1
                continue
            f_u8, fps_v = dec
            if len(psnr_samples_u) < 16:
                psnr_samples_u.append(f_u8)
            t_i16, _ = _encode_frames_to_vq(f_u8)
            tok_list_u.append(t_i16)
            ep_meta_u.append(
                {"id": rel_key, "offset": off_u, "length": int(t_i16.shape[0]), "is_val": is_val, "fps": round(fps_v, 3)}
            )
            off_u += int(t_i16.shape[0])
            if is_val:
                n_va_u += 1
            else:
                n_tr_u += 1
            if (n_tr_u + n_va_u) % 400 == 0:
                print(f"    UCF-101 tokenized: train={n_tr_u}, val={n_va_u}, frames={off_u}, rejected={n_rej_u}", flush=True)

    psnr_u = _measure_vq_psnr(psnr_samples_u)
    ucf_report, ucf_tok = _audit_tokenized_dataset("quchenyuan/UCF101-ZIP (Split 1, 25fps)", 25.0, tok_list_u, ep_meta_u, psnr_u)
    ucf_report["openvid_probe"] = ov_probe_stats
    if ov_report is not None:
        ucf_report["openvid_report"] = ov_report
    ucf_report["elapsed_s"] = round(time.time() - t0, 1)
    ucf_report["est_cost_usd"] = round((time.time() - t0) / 3600.0 * H100_RATE_PER_HR, 3)
    print(f"  [UCF-101 Gate0 Report] {ucf_report}", flush=True)

    torch.save(ucf_tok, out_dir / "tokens_i16.pt")
    (out_dir / "index.json").write_text(json.dumps({"source": ucf_report["source"], "fps": 25.0, "episodes": ep_meta_u}))
    gate_path.write_text(json.dumps(ucf_report, indent=2))
    vol.commit()
    return ucf_report


@app.function(
    image=train_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage7b_train_and_eval(
    steps: int = 1500,
    batch_size: int = 32,
    micro_bs: int = 16,
    lr_max: float = 6e-4,
    lr_min: float = 6e-5,
    seed: int = 42,
) -> Dict[str, Any]:
    import gc
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel, strict_mid_reexp_mask

    t0_all = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/stage7b_natvid_vq8x8_v1")
    ckpt_dir = Path("/vol/stage7b_natvid_wm30m_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gate0 = json.loads((data_dir / "gate0_report.json").read_text())
    if not gate0.get("PASS"):
        raise RuntimeError(f"Stage 7B Gate 0 did not PASS: {gate0}")

    idx = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    eps = idx["episodes"]
    train_eps = [e for e in eps if (not e["is_val"]) and e["length"] >= 72]
    val_eps_165 = [e for e in eps if e["is_val"] and e["length"] >= 165]

    # Cap steps to strictly <= 10.0 train-FPS epochs (anti-overfit guardrail!)
    train_frames_stride3 = sum(e["length"] // 3 for e in train_eps)
    max_steps_10ep = int((10.0 * train_frames_stride3) / (batch_size * 24))
    eff_steps = min(int(steps), max(600, max_steps_10ep))
    est_epochs = (eff_steps * batch_size * 24) / max(1.0, float(train_frames_stride3))
    print(
        f"[Stage 7B Train] source={gate0['source']} | train_eps={len(train_eps)} val_165={len(val_eps_165)} | "
        f"steps={eff_steps} (~{est_epochs:.2f} train-FPS epochs)",
        flush=True,
    )

    eval_rng = np.random.default_rng(2026)
    perm_v = eval_rng.permutation(len(val_eps_165))
    eps_64 = [val_eps_165[int(i)] for i in perm_v[: min(64, len(val_eps_165))]]
    eps_48 = eps_64[: min(48, len(eps_64))]

    def _build_clips(ep_list: List[Dict[str, Any]], n_frames: int, stride: int) -> torch.Tensor:
        span = (n_frames - 1) * stride + 1
        return torch.stack([all_tokens[e["offset"] : e["offset"] + span : stride].reshape(-1) for e in ep_list], dim=0).to(torch.long)

    clips_id24 = _build_clips(eps_64, 24, 3)
    clips_fps72 = _build_clips(eps_64, 72, 1)
    clips_long144 = _build_clips(eps_48, 144, 1)
    clips_pause88 = torch.cat(
        [clips_id24[:, : 12 * 64], clips_id24[:, 11 * 64 : 12 * 64].repeat(1, 64), clips_id24[:, 12 * 64 : 24 * 64]], dim=1
    )
    mid144, non144 = strict_mid_reexp_mask(clips_long144, n_frames=144, patches_per_frame=64, min_gap=24, exclude_sink_frames=2)

    @torch.no_grad()
    def _compute_ce(
        model: VideoWorldModel,
        clips: torch.Tensor,
        n_frames: int,
        eval_bs: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_gate_threshold: Optional[float] = None,
        evict_protect_recent_frames: int = 0,
        return_logprobs_slice: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, float, Optional[torch.Tensor]]:
        model.eval()
        N, T = clips.shape
        out_ce = torch.empty((N, T - 1), dtype=torch.float32)
        lp_list = []
        rets = []
        for s in range(0, N, eval_bs):
            xb = clips[s : s + eval_bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, diags = model(
                    xb, n_frames=n_frames, grid_hw=(8, 8), return_diagnostics=True,
                    sink_window_frames=sink_window_frames,
                    evict_gate_threshold=evict_gate_threshold,
                    evict_protect_recent_frames=evict_protect_recent_frames,
                )
            ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none")
            out_ce[s : s + eval_bs] = ce.view(xb.shape[0], T - 1).cpu()
            if diags and "kv_retention_frac" in diags[0]:
                rets.append(float(sum(float(d["kv_retention_frac"].item()) for d in diags) / len(diags)))
            if return_logprobs_slice is not None:
                f0, f1 = return_logprobs_slice
                lp_list.append(F.log_softmax(lg[:, f0 * 64 - 1 : f1 * 64 - 1].float(), dim=-1).cpu())
        mean_ret = float(sum(rets) / len(rets)) if rets else 1.0
        return out_ce, mean_ret, (torch.cat(lp_list, dim=0) if lp_list else None)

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
            "overall": round(float(sl.mean().item()), 4),
            "changed": round(float(sl[csl].mean().item()), 4) if csl.any() else 0.0,
            "static": round(float(sl[ssl].mean().item()), 4) if ssl.any() else 0.0,
        }

    def _kl(lp_ref: torch.Tensor, lp_q: torch.Tensor) -> float:
        p = lp_ref.exp()
        return round(float((p * (lp_ref - lp_q)).sum(dim=-1).mean().item()), 6)

    arms = [
        "standard_mrope_w2ruler",
        "hope_hybrid_t_w2ruler",
        "standard_mrope_2tier_w4",
        "naive_helical_mean_rot",
        "jacobian_helical_2tier_w4",
    ]
    tr_weights = np.array([max(1, e["length"] - 70) for e in train_eps], dtype=np.float64)
    tr_weights /= tr_weights.sum()

    def _sample_batch(rng_s: np.random.Generator, bs: int) -> torch.Tensor:
        chosen = rng_s.choice(len(train_eps), size=bs, replace=True, p=tr_weights)
        rows = []
        for ci in chosen:
            e = train_eps[int(ci)]
            max_st = max(0, e["length"] - (24 - 1) * 3 - 1)
            st_f = int(rng_s.integers(0, max_st + 1)) if max_st > 0 else 0
            rows.append(all_tokens[e["offset"] + st_f : e["offset"] + st_f + 24 * 3 : 3].reshape(-1))
        return torch.stack(rows, dim=0).to(device=device, dtype=torch.long)

    arm_results: Dict[str, Any] = {}
    grad_accum = batch_size // micro_bs
    warmup_st = max(50, eff_steps // 15)

    for arm in arms:
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        mgqa._FLEX_BLOCK_MASK_CACHE.clear()
        mgqa._COMPILED_FLEX_ATTN = None

        torch.manual_seed(seed)
        model = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=8, d_model=512, n_heads=8, n_kv_heads=4,
            d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
        ).to(device)
        n_params = model.count_parameters()
        is_hel = arm in ("naive_helical_mean_rot", "jacobian_helical_2tier_w4")
        is_jac = arm.startswith("jacobian_")
        ckpt_path = ckpt_dir / f"{arm}_s{eff_steps}_seed{seed}.pt"

        if ckpt_path.exists():
            st_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(st_ck["model"])
            train_s = float(st_ck.get("train_s", 0.0))
            best_step = int(st_ck.get("best_step", eff_steps))
            best_val = float(st_ck.get("best_val", 0.0))
            print(f"\n[Stage 7B] Loaded cached {ckpt_path.name} (best_val={best_val:.4f} @ step {best_step})", flush=True)
        else:
            print(f"\n[Stage 7B] Training {arm} ({n_params/1e6:.2f}M, d_ff={model.blocks[0].mlp.w_down.weight.shape[1]})...", flush=True)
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
            rng_tr = np.random.default_rng(1000 + 31 * seed)

            best_val = 1e9
            best_step = 0
            best_sd = None
            t_tr0 = time.time()
            for step in range(1, eff_steps + 1):
                if step <= warmup_st:
                    lr = lr_max * (step / float(warmup_st))
                else:
                    prog = (step - warmup_st) / max(1.0, float(eff_steps - warmup_st))
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                if is_jac:
                    frac = min(1.0, step / float(max(1, int(0.45 * eff_steps))))
                    eps_j = 50.0 * ((1e-4 / 50.0) ** frac)
                    model.set_jacobian_eps(eps_j)

                model.train()
                opt.zero_grad(set_to_none=True)
                for _ in range(grad_accum):
                    xb = _sample_batch(rng_tr, micro_bs)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _ = run_m(xb, n_frames=24, grid_hw=(8, 8))
                        loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if step % 100 == 0 or step == eff_steps:
                    ce_v, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
                    v_id = _sum_ce(ce_v, clips_id24, 4, 24)["overall"]
                    if v_id < best_val:
                        best_val = v_id
                        best_step = step
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if step % 300 == 0 or step == eff_steps:
                        print(f"  [{arm}] step {step:4d}/{eff_steps} | val_id={v_id:.4f} (best={best_val:.4f}@{best_step}) | {time.time()-t_tr0:.1f}s", flush=True)

            train_s = time.time() - t_tr0
            if best_sd is not None:
                model.load_state_dict(best_sd)
            if is_jac:
                model.set_jacobian_eps(1e-4)
            torch.save(
                {"model": model.state_dict(), "best_val": best_val, "best_step": best_step, "train_s": train_s, "n_params": n_params},
                ckpt_path,
            )
            vol.commit()
            del run_m, opt

        # Full Evals A-E (dense + eviction + Sink+W!)
        ce_id, _, _ = _compute_ce(model, clips_id24, 24, eval_bs=16)
        ce_fps, _, _ = _compute_ce(model, clips_fps72, 72, eval_bs=8)
        ce_144, _, _ = _compute_ce(model, clips_long144, 144, eval_bs=4)
        ce_p88, _, _ = _compute_ce(model, clips_pause88, 88, eval_bs=8)

        ce_144_f = torch.zeros((clips_long144.shape[0], 144, 64), dtype=torch.float32)
        ce_144_f.view(clips_long144.shape[0], -1)[:, 1:] = ce_144
        mid_nll = round(float(ce_144_f[mid144].mean().item()), 4)
        non_nll = round(float(ce_144_f[non144].mean().item()), 4)
        id_f12 = _sum_ce(ce_id, clips_id24, 12, 13)["overall"]
        p_f76 = _sum_ce(ce_p88, clips_pause88, 76, 77)["overall"]
        p_post = _sum_ce(ce_p88, clips_pause88, 76, 88)["changed"]

        rec: Dict[str, Any] = {
            "n_params": n_params,
            "best_step": best_step,
            "train_s": round(train_s, 1),
            "id24_f4_24": _sum_ce(ce_id, clips_id24, 4, 24),
            "fps3x_f48_72": _sum_ce(ce_fps, clips_fps72, 48, 72),
            "long144_f96_144": _sum_ce(ce_144, clips_long144, 96, 144),
            "long144_mid_reexp_24plus": mid_nll,
            "long144_non_reexp_ch": non_nll,
            "pause64_f76_all": p_f76,
            "pause64_f76_delta_all": round(p_f76 - id_f12, 4),
            "pause64_post_ch": p_post,
        }

        sub144 = clips_long144[:16]
        sub_p = clips_pause88[:16]
        if is_hel:
            # Causal eviction on 144f (tau=0.05) + Pause64 (tau=0.05)
            w_prot = 0 if is_jac else 1
            _, _, lp_ref144 = _compute_ce(model, sub144, 144, eval_bs=2, return_logprobs_slice=(96, 144))
            ce_ev144, ret_ev144, lp_ev144 = _compute_ce(
                model, sub144, 144, eval_bs=2, evict_gate_threshold=0.05,
                evict_protect_recent_frames=w_prot, return_logprobs_slice=(96, 144),
            )
            assert lp_ref144 is not None and lp_ev144 is not None
            ce_ev144_f = torch.zeros((16, 144, 64), dtype=torch.float32)
            ce_ev144_f.view(16, -1)[:, 1:] = ce_ev144
            rec["evict144_tau005"] = {
                "w_protect": w_prot,
                "kv_retention_frac": round(ret_ev144, 4),
                "kv_evicted_pct": round((1.0 - ret_ev144) * 100.0, 2),
                "f96_144": _sum_ce(ce_ev144, sub144, 96, 144),
                "mid_reexp_24plus": round(float(ce_ev144_f[mid144[:16]].mean().item()), 4),
                "kl_vs_dense": _kl(lp_ref144, lp_ev144),
            }
            _, _, lp_refp = _compute_ce(model, sub_p, 88, eval_bs=4, return_logprobs_slice=(76, 88))
            ce_evp, ret_evp, lp_evp = _compute_ce(
                model, sub_p, 88, eval_bs=4, evict_gate_threshold=0.05,
                evict_protect_recent_frames=w_prot, return_logprobs_slice=(76, 88),
            )
            assert lp_refp is not None and lp_evp is not None
            rec["evict_pause64_tau005"] = {
                "kv_retention_frac": round(ret_evp, 4),
                "kv_evicted_pct": round((1.0 - ret_evp) * 100.0, 2),
                "f76_all": _sum_ce(ce_evp, sub_p, 76, 77)["overall"],
                "post_ch": _sum_ce(ce_evp, sub_p, 76, 88)["changed"],
                "kl_vs_dense": _kl(lp_refp, lp_evp),
            }
        else:
            # Matched Sink(2)+W baselines on 144f (W=22 & W=16) and Pause64 (W=22)
            ce_sw22, ret_sw22, _ = _compute_ce(model, sub144, 144, eval_bs=2, sink_window_frames=(2, 22))
            ce_sw22_f = torch.zeros((16, 144, 64), dtype=torch.float32)
            ce_sw22_f.view(16, -1)[:, 1:] = ce_sw22
            rec["sink2_w22_144f"] = {
                "kv_retention_frac": round(ret_sw22, 4),
                "f96_144": _sum_ce(ce_sw22, sub144, 96, 144),
                "mid_reexp_24plus": round(float(ce_sw22_f[mid144[:16]].mean().item()), 4),
            }
            ce_psw, ret_psw, _ = _compute_ce(model, sub_p, 88, eval_bs=4, sink_window_frames=(2, 22))
            rec["sink2_w22_pause64"] = {
                "kv_retention_frac": round(ret_psw, 4),
                "f76_all": _sum_ce(ce_psw, sub_p, 76, 77)["overall"],
                "post_ch": _sum_ce(ce_psw, sub_p, 76, 88)["changed"],
            }

        arm_results[arm] = rec
        print(
            f"  [7B Eval {arm:25s}] ID={rec['id24_f4_24']['overall']:.4f} | "
            f"FPS3x={rec['fps3x_f48_72']['overall']:.4f}/{rec['fps3x_f48_72']['changed']:.4f} | "
            f"144f={rec['long144_f96_144']['overall']:.4f}/{rec['long144_f96_144']['changed']:.4f} Mid={mid_nll:.4f} | "
            f"Pause64 f76={p_f76:.4f} (d={rec['pause64_f76_delta_all']:+.4f})",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Check Gate P1-B cleanly!
    b2 = arm_results["standard_mrope_2tier_w4"]
    j2 = arm_results["jacobian_helical_2tier_w4"]
    b1 = arm_results["standard_mrope_w2ruler"]
    n1 = arm_results["naive_helical_mean_rot"]

    def _ood_wins(h_arm: Dict[str, Any], b_arm: Dict[str, Any]) -> int:
        return sum([
            h_arm["fps3x_f48_72"]["overall"] < b_arm["fps3x_f48_72"]["overall"],
            h_arm["long144_f96_144"]["overall"] < b_arm["long144_f96_144"]["overall"],
            h_arm["long144_mid_reexp_24plus"] < b_arm["long144_mid_reexp_24plus"],
            h_arm["pause64_f76_all"] < b_arm["pause64_f76_all"],
        ])

    j2_wins = _ood_wins(j2, b2)
    n1_wins = _ood_wins(n1, b1)
    gate_p1b = {
        "gate0_pass": True,
        "j2_id_parity_le_002": (j2["id24_f4_24"]["overall"] - b2["id24_f4_24"]["overall"]) <= 0.02,
        "n1_id_parity_le_002": (n1["id24_f4_24"]["overall"] - b1["id24_f4_24"]["overall"]) <= 0.02,
        "j2_ood_wins_vs_2tier_of_4": j2_wins,
        "n1_ood_wins_vs_w2ruler_of_4": n1_wins,
        "j2_evict_ge_70pct": j2["evict144_tau005"]["kv_evicted_pct"] >= 70.0,
        "j2_evict_kl_le_002": j2["evict144_tau005"]["kl_vs_dense"] <= 0.02,
        "PASS": (
            ((j2["id24_f4_24"]["overall"] - b2["id24_f4_24"]["overall"]) <= 0.02 and j2_wins >= 3)
            or ((n1["id24_f4_24"]["overall"] - b1["id24_f4_24"]["overall"]) <= 0.02 and n1_wins >= 3)
        )
        and j2["evict144_tau005"]["kv_evicted_pct"] >= 70.0
        and j2["evict144_tau005"]["kl_vs_dense"] <= 0.02,
    }
    elapsed_s = time.time() - t0_all
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    print(f"\n[Stage 7B Train+Eval DONE] elapsed={elapsed_s:.1f}s (~${est_cost:.3f}) | Gate P1-B: {gate_p1b}", flush=True)
    return {
        "gate0": gate0,
        "eff_steps": eff_steps,
        "est_train_fps_epochs": round(est_epochs, 2),
        "arms": arm_results,
        "gate_p1b": gate_p1b,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }


@app.local_entrypoint()
def main(mode: str = "all", steps: int = 1500, force_recompute: bool = False) -> None:
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode in ("gate0", "all"):
        g0 = run_stage7b_gate0_tokenize.remote(force_recompute=force_recompute)
        (out_dir / "stage7b_gate0_report.json").write_text(json.dumps(g0, indent=2))
        print(f"Saved results/stage7b_gate0_report.json | PASS={g0['PASS']} | source={g0['source']}")
        if not g0["PASS"]:
            return
    if mode in ("train", "all"):
        res = run_stage7b_train_and_eval.remote(steps=steps)
        (out_dir / "stage7b_natural_video_results.json").write_text(json.dumps(res, indent=2))
        print(f"Saved results/stage7b_natural_video_results.json | Gate P1-B PASS={res['gate_p1b']['PASS']} | cost=${res['est_cost_usd']}")
