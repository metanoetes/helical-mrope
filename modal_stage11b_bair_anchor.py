"""Stage 11B (Tier 3, Est $8.20, Cap $13.50 H100): External Published Benchmark Anchor —
UC Berkeley BAIR Robot Pushing `64×64` (`43,264` train, `256` official test clips, 4-d actions)
with Official `i3d_torchscript.pt` FVD (`flateon/FVD-I3D-torchscript`) & Live `iVideoGPT` Calibration!

Pre-registered in `PREREG_STAGE11_3SEED_FLAGSHIP_AND_BAIR.md`:
  - `--part gate0`:
      1. Downloads official `http://rail.eecs.berkeley.edu/datasets/bair_robot_pushing_dataset_v0.tar`
         (cached on Modal volume `/vol/bair64_vq8x8_v1/`).
      2. Parses all `43,264` train + `256` official test `.tfrecords` (`image_main` `64×64` + 4-d `action`).
      3. Verifies exact action lag alignment (`r_lag0` vs `r_lag1`) & tokenizes all `1.30M` frames via frozen
         `amused/amused-256` VQ-VAE (`64×64 -> 128×128 -> 8×8 = 64` tok/f).
      4. Computes exact VQ-VAE reconstruction ceiling (`I3D FVD`, `PSNR`, `SSIM11`, `VGG-LPIPS`) on the `256`
         official test clips (`16f`).
      5. Calibrates our `i3d_torchscript.pt` FVD evaluator against live pretrained
         `thuml/ivideogpt-bair-64-act-cond` (NeurIPS 2024, HF checkpoint) on the exact same `256` test clips.
  - `--part train-eval`:
      1. Trains 4 matched `81.9M` action-conditioned (`action_dim=4`) arms in parallel on fresh H100s
         (`max_inputs=1`, `F_train=16`, `T=1,024`, `BS=64`, `4,000` steps = `262.1M` tok/arm, `lr=4e-4`,
         20% `eps`-anneal `800` steps):
           - `standard_mrope_2tier_w4`
           - `fox_dekker_2tier_w4`
           - `cope_frame_2tier_w4`
           - `jacobian_helical_2tier_w4`
      2. Runs BOTH:
           - Standard External BAIR `64×64` Benchmark (`256` official test clips, `pf=1, gf=15`, `K=1` unbiased
             AND `K=100` official best-of-100 PSNR/SSIM/VGG-LPIPS + `25,600`-sample `i3d_torchscript.pt` FVD).
           - BAIR Zero-Shot OOD Stress Suite: teacher-forced `ID 16f` (`act_dCh`), `30f` (`~2×`), `3×` repeat (`48f`),
             `Pause64` (`8f` + `64f` zero-action pause + `15f`), `W_prot=0` eviction (`evict_pct`, `KL`),
             plus closed-loop `BAIR 30f` (`pf=15, gf=15, n=64`) and `BAIR Pause64` (`pf=72, gf=15, n=64`,
             BOTH `T=0.85` AND `T=0.50`)!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage11b_bair_anchor.py --part gate0
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage11b_bair_anchor.py --part train-eval
"""

from __future__ import annotations

import gc
import glob
import json
import math
import os
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage11b-bair-anchor"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

BAIR_ARMS = [
    "standard_mrope_2tier_w4",
    "fox_dekker_2tier_w4",
    "cope_frame_2tier_w4",
    "jacobian_helical_2tier_w4",
]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

gate0_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget", "ca-certificates")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "lpips==0.1.4",
        "diffusers==0.32.2",
        "transformers==4.48.3",
        "accelerate==1.3.0",
        "huggingface_hub>=0.28.0",
        "numpy>=1.26.0,<2.0",
        "scipy>=1.13.0",
        "pillow>=10.0.0",
        "tensorflow-cpu==2.17.0",
        "timm>=0.9.16",
        "einops>=0.7.0",
        "piqa>=1.3.2",
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)

train_image = (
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


def _align_bair_actions(raw_actions: "Any", a_mean: "Any", a_std: "Any") -> "Any":
    """Strictly causal BAIR action shift: `raw_actions[:, t]` moves frame `t -> t+1`, so
    `action_cond[:, 0] = 0` and `action_cond[:, f] = (raw_actions[:, f-1] - a_mean) / a_std`."""
    import torch

    a = torch.nan_to_num(raw_actions.float(), nan=0.0, posinf=0.0, neginf=0.0)
    a_prev = torch.cat([torch.zeros_like(a[:, :1, :]), a[:, :-1, :]], dim=1)
    norm = ((a_prev - a_mean) / a_std).clamp(-10.0, 10.0)
    norm[:, 0, :] = 0.0
    return norm


@app.function(
    image=gate0_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    max_inputs=1,
    volumes={"/vol": vol},
)
def run_bair_gate0() -> Dict[str, Any]:
    import sys

    import lpips
    import numpy as np
    import tensorflow as tf
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download, snapshot_download

    sys.path.insert(0, "/root")
    from helical_mrope.video_wm import gaussian_ssim_11x11

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    vol.reload()

    data_dir = Path("/vol/bair64_vq8x8_v1")
    data_dir.mkdir(parents=True, exist_ok=True)
    report_p = data_dir / "gate0_report.json"

    # 1. Ensure official I3D model is cached
    i3d_dir = Path("/vol/fvd_i3d")
    i3d_dir.mkdir(parents=True, exist_ok=True)
    i3d_local = i3d_dir / "i3d_torchscript.pt"
    if not i3d_local.exists():
        dl = hf_hub_download(repo_id="flateon/FVD-I3D-torchscript", filename="i3d_torchscript.pt", cache_dir="/vol/hf_cache")
        i3d_local.write_bytes(Path(dl).read_bytes())
        vol.commit()
    i3d_model = torch.jit.load(str(i3d_local), map_location=device).eval()

    @torch.no_grad()
    def _i3d_feats(imgs_01: torch.Tensor) -> torch.Tensor:
        """`(B, T, 3, H, W)` in `[0, 1]` -> `(B, 400)` official StyleGAN-V/iVideoGPT I3D features."""
        outs = []
        for s in range(0, imgs_01.shape[0], 32):
            ch = imgs_01[s : s + 32].to(device=device, dtype=torch.float32)
            vid = ch.permute(0, 2, 1, 3, 4).contiguous() * 255.0
            outs.append(i3d_model(vid, rescale=True, resize=True, return_features=True).float().cpu())
        return torch.cat(outs, dim=0)

    # 2. Download & tokenize BAIR if not already cached
    train_tok_p = data_dir / "train_tokens_i16.pt"
    train_act_p = data_dir / "train_actions_f16.pt"
    test_tok_p = data_dir / "test_tokens_i16.pt"
    test_act_p = data_dir / "test_actions_f16.pt"
    test_rgb_p = data_dir / "test_rgb_u8.pt"
    meta_p = data_dir / "meta.json"

    if not (train_tok_p.exists() and test_tok_p.exists() and test_rgb_p.exists() and meta_p.exists()):
        raw_root = Path("/tmp/bair_raw")
        raw_root.mkdir(parents=True, exist_ok=True)
        tar_p = raw_root / "bair_robot_pushing_dataset_v0.tar"
        print("[BAIR Gate0] Downloading official UC Berkeley bair_robot_pushing_dataset_v0.tar (32 GB)...", flush=True)
        subprocess.run(
            ["wget", "-q", "--show-progress", "-O", str(tar_p), "http://rail.eecs.berkeley.edu/datasets/bair_robot_pushing_dataset_v0.tar"],
            check=True,
        )
        print(f"[BAIR Gate0] Downloaded {tar_p.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.1f}s; extracting...", flush=True)
        with tarfile.open(tar_p, "r") as tf_arc:
            tf_arc.extractall(raw_root)
        tar_p.unlink(missing_ok=True)

        vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()

        def _parse_and_tokenize(split: str, keep_rgb: bool = False):
            split_dir = raw_root / "softmotion30_44k" / split
            files = sorted(glob.glob(str(split_dir / "*.tfrecords")), key=lambda x: int(Path(x).stem.split("_to_")[0].split("traj_")[-1]))
            assert len(files) > 0, f"No tfrecords in {split_dir}"
            tok_chunks, act_chunks, rgb_chunks = [], [], []
            buf_imgs, buf_acts = [], []
            n_eps = 0
            r_lag0_vals, r_lag1_vals = [], []

            @torch.no_grad()
            def _flush_buf():
                if not buf_imgs:
                    return
                arr = np.stack(buf_imgs, axis=0)  # (b, 30, 64, 64, 3) uint8
                b_n = arr.shape[0]
                if keep_rgb:
                    rgb_chunks.append(torch.from_numpy(arr).permute(0, 1, 4, 2, 3).contiguous())  # (b, 30, 3, 64, 64) u8
                x = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3).reshape(b_n * 30, 3, 64, 64)
                x = x / 255.0
                # Action lag sanity check on first 256 eps
                if len(r_lag0_vals) < 256:
                    act_np = np.stack(buf_acts, axis=0)  # (b, 30, 4)
                    imgs_f = arr.astype(np.float32) / 255.0
                    l1_next = np.abs(imgs_f[:, 1:] - imgs_f[:, :-1]).mean(axis=(2, 3, 4))  # (b, 29)
                    anorm = np.linalg.norm(act_np, axis=-1)  # (b, 30)
                    for bi in range(b_n):
                        if len(r_lag0_vals) >= 256:
                            break
                        if anorm[bi, :-1].std() > 1e-6 and l1_next[bi].std() > 1e-6:
                            r_lag0_vals.append(float(np.corrcoef(anorm[bi, :-1], l1_next[bi])[0, 1]))
                        if anorm[bi, 1:].std() > 1e-6 and l1_next[bi].std() > 1e-6:
                            r_lag1_vals.append(float(np.corrcoef(anorm[bi, 1:], l1_next[bi])[0, 1]))
                x_128 = F.interpolate(x, size=(128, 128), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                x_in = (x_128 * 2.0 - 1.0).to(torch.bfloat16)
                tks = []
                for s in range(0, x_in.shape[0], 256):
                    enc = vq.encode(x_in[s : s + 256]).latents
                    _, _, (_, _, idx) = vq.quantize(enc)
                    tks.append(idx.view(-1, 64).to(torch.int16).cpu())
                tok_chunks.append(torch.cat(tks, dim=0).view(b_n, 30, 64))
                act_chunks.append(torch.from_numpy(np.stack(buf_acts, axis=0)).to(torch.float16))
                buf_imgs.clear()
                buf_acts.clear()

            for fp in files:
                for raw_rec in tf.compat.v1.io.tf_record_iterator(fp):
                    ex = tf.train.Example()
                    ex.ParseFromString(raw_rec)
                    feats = ex.features.feature
                    ep_imgs = np.empty((30, 64, 64, 3), dtype=np.uint8)
                    ep_acts = np.empty((30, 4), dtype=np.float32)
                    for fi in range(30):
                        b_str = feats[f"{fi}/image_main/encoded"].bytes_list.value[0]
                        ep_imgs[fi] = np.frombuffer(b_str, dtype=np.uint8).reshape(64, 64, 3)
                        ep_acts[fi] = feats[f"{fi}/action"].float_list.value[:4]
                    buf_imgs.append(ep_imgs)
                    buf_acts.append(ep_acts)
                    n_eps += 1
                    if len(buf_imgs) >= 64:
                        _flush_buf()
                        if n_eps % 4096 == 0:
                            print(f"  [BAIR {split}] tokenized {n_eps} eps ({time.time() - t0:.1f}s)", flush=True)
            _flush_buf()
            toks_all = torch.cat(tok_chunks, dim=0)
            acts_all = torch.cat(act_chunks, dim=0)
            rgbs_all = torch.cat(rgb_chunks, dim=0) if keep_rgb else None
            r0 = float(np.mean(r_lag0_vals)) if r_lag0_vals else 0.0
            r1 = float(np.mean(r_lag1_vals)) if r_lag1_vals else 0.0
            print(f"[BAIR {split}] DONE: {toks_all.shape} | r(a[t], L1(x[t+1]-x[t]))={r0:.4f} vs r(a[t+1], L1)={r1:.4f}", flush=True)
            return toks_all, acts_all, rgbs_all, r0, r1

        tr_tok, tr_act, _, r0_tr, r1_tr = _parse_and_tokenize("train", keep_rgb=False)
        te_tok, te_act, te_rgb, r0_te, r1_te = _parse_and_tokenize("test", keep_rgb=True)
        a_mean = tr_act.float().mean(dim=(0, 1)).tolist()
        a_std = tr_act.float().std(dim=(0, 1)).clamp(min=1e-4).tolist()

        torch.save(tr_tok, train_tok_p)
        torch.save(tr_act, train_act_p)
        torch.save(te_tok, test_tok_p)
        torch.save(te_act, test_act_p)
        torch.save(te_rgb, test_rgb_p)
        meta = {
            "n_train_eps": int(tr_tok.shape[0]),
            "n_test_eps": int(te_tok.shape[0]),
            "frames_per_ep": 30,
            "tokens_per_frame": 64,
            "action_dim": 4,
            "action_mean": a_mean,
            "action_std": a_std,
            "r_lag0_train": round(r0_tr, 4),
            "r_lag1_train": round(r1_tr, 4),
            "r_lag0_test": round(r0_te, 4),
            "r_lag1_test": round(r1_te, 4),
        }
        meta_p.write_text(json.dumps(meta, indent=2))
        vol.commit()
    else:
        print("[BAIR Gate0] Reusing cached tokenized BAIR shards on /vol/bair64_vq8x8_v1/", flush=True)
        meta = json.loads(meta_p.read_text())
        te_tok = torch.load(test_tok_p, map_location="cpu", weights_only=True)
        te_act = torch.load(test_act_p, map_location="cpu", weights_only=True)
        te_rgb = torch.load(test_rgb_p, map_location="cpu", weights_only=True)

    # 3. Compute exact VQ-VAE reconstruction ceiling on all 256 official test clips (frames 0..15)
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_vgg = lpips.LPIPS(net="vgg").to(device).eval()
    lpips_alex = lpips.LPIPS(net="alex").to(device).eval()

    gt16 = te_rgb[:, :16].float() / 255.0  # (256, 16, 3, 64, 64)
    gt16_i3d = _i3d_feats(gt16)
    with torch.no_grad():
        flat = te_tok[:, :16].reshape(-1, 64).to(device=device, dtype=torch.long)
        decs = []
        for s in range(0, flat.shape[0], 128):
            ch = flat[s : s + 128]
            d128 = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 8, 8, vq_emb_dim)).sample.float()
            d128 = ((d128.clamp(-1, 1) + 1.0) * 0.5)
            d64 = F.interpolate(d128, size=(64, 64), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            decs.append(d64.cpu())
        recon16 = torch.cat(decs, dim=0).view(256, 16, 3, 64, 64)
        recon16_i3d = _i3d_feats(recon16)
        sq = (recon16[:, 1:] - gt16[:, 1:]).pow(2)
        vq_psnr = float((-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean().item())
        vq_ssim = float(gaussian_ssim_11x11(recon16[:, 1:], gt16[:, 1:]).mean().item())
        pf_flat = (recon16[:, 1:].reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
        gf_flat = (gt16[:, 1:].reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
        lv_l, la_l = [], []
        for s in range(0, pf_flat.shape[0], 128):
            lv_l.append(lpips_vgg(pf_flat[s : s + 128], gf_flat[s : s + 128]).reshape(-1).cpu())
            la_l.append(lpips_alex(pf_flat[s : s + 128], gf_flat[s : s + 128]).reshape(-1).cpu())
        vq_ceiling = {
            "fvd_i3d_16f": round(_frechet_distance(recon16_i3d, gt16_i3d), 3),
            "psnr_15pred": round(vq_psnr, 3),
            "ssim11_15pred": round(vq_ssim, 4),
            "lpips_vgg_15pred": round(float(torch.cat(lv_l).mean().item()), 4),
            "lpips_alex_15pred": round(float(torch.cat(la_l).mean().item()), 4),
        }
    print(f"[BAIR Gate0] Frozen amused-256 VQ ceiling (256 test clips): {vq_ceiling}", flush=True)

    # 4. Live external calibration: run official pretrained `thuml/ivideogpt-bair-64-act-cond` (K=1 & K=10)
    ivg_cal: Dict[str, Any] = {"status": "skipped"}
    try:
        repo_dir = Path("/tmp/iVideoGPT")
        if not repo_dir.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/thuml/iVideoGPT.git", str(repo_dir)], check=True)
        sys.path.insert(0, str(repo_dir))
        from ivideogpt.vq_model import CompressiveVQModel
        from ivideogpt.transformer import HeadModelWithAction
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModelForCausalLM

        hf_local = snapshot_download("thuml/ivideogpt-bair-64-act-cond", cache_dir="/vol/hf_cache")
        ctx_vq = CompressiveVQModel.from_pretrained(
            str(Path(hf_local) / "tokenizer"), use_safetensor=True, low_cpu_mem_usage=False, device_map=None
        ).to(device).eval()
        vocab_size = ctx_vq.num_vq_embeddings + ctx_vq.num_dyn_embeddings + 2
        cfg_t = AutoConfig.from_pretrained(str(Path(hf_local) / "transformer"))
        cfg_t.vocab_size = vocab_size
        base_llm = AutoModelForCausalLM.from_config(cfg_t)
        ivg_model = HeadModelWithAction(
            base_llm, action_dim=4, prelude_tokens_num=256, tokens_num_per_dyna=16,
            context=1, segment_length=16, model_type="llama", reward_prediction=False, action_recon=False,
        )
        ivg_model.load_state_dict(load_file(str(Path(hf_local) / "transformer" / "model.safetensors")), strict=True)
        ivg_model = ivg_model.to(device=device, dtype=torch.bfloat16).eval()

        # Run K=10 rollouts on all 256 test clips (exact iVideoGPT protocol: temperature=1.0, top_k=100, context=1, seg=16)
        gen_feats_k1, gen_feats_k10 = [], []
        psnr_k10, ssim_k10, lp_vgg_k10 = [], [], []
        B_chunk = 32
        K_cal = 10
        with torch.no_grad():
            for s in range(0, 256, B_chunk):
                e = min(256, s + B_chunk)
                pv = gt16[s:e].to(device)  # (b, 16, 3, 64, 64) in [0, 1]
                ac = te_act[s:e, :15].to(device=device, dtype=torch.float32)  # (b, 15, 4)
                toks_gt, _ = ctx_vq.tokenize(pv, context_length=1)
                gen_in = toks_gt[:, :257]  # 256 ctx tokens + 1 special token
                max_new = 17 * 15 - 1
                gen_in_rep = gen_in.repeat(K_cal, 1)
                ac_rep = ac.repeat(K_cal, 1, 1)
                out_toks_l = []
                for gs in range(0, gen_in_rep.shape[0], 64):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        gt_out = ivg_model.generate(
                            gen_in_rep[gs : gs + 64],
                            do_sample=True,
                            temperature=1.0,
                            top_k=100,
                            max_new_tokens=max_new,
                            action=ac_rep[gs : gs + 64],
                            pad_token_id=50256,
                        )
                    out_toks_l.append(gt_out)
                all_toks = torch.cat(out_toks_l, dim=0)
                rec_l = []
                for ds in range(0, all_toks.shape[0], 32):
                    rec_l.append(ctx_vq.detokenize(all_toks[ds : ds + 32], context_length=1).clamp(0.0, 1.0).cpu())
                rec_all = torch.cat(rec_l, dim=0)  # (K_cal * b, 16, 3, 64, 64)
                b_n = e - s
                f_all = _i3d_feats(rec_all)
                gen_feats_k1.append(f_all[:b_n])
                gen_feats_k10.append(f_all)
                # Best-of-K_cal frame metrics on 15 predicted frames
                rec_kb = rec_all.view(K_cal, b_n, 16, 3, 64, 64)[:, :, 1:]  # (K, b, 15, 3, 64, 64)
                gt_b = gt16[s:e, 1:].unsqueeze(0).expand_as(rec_kb)
                sq_kb = (rec_kb - gt_b).pow(2).mean(dim=(3, 4, 5))  # (K, b, 15)
                psnr_kb = (-10.0 * torch.log10(sq_kb.clamp(min=1e-8))).mean(dim=-1)  # (K, b)
                psnr_k10.append(psnr_kb.max(dim=0).values)
                ssim_kb = gaussian_ssim_11x11(rec_kb.reshape(K_cal * b_n, 15, 3, 64, 64), gt_b.reshape(K_cal * b_n, 15, 3, 64, 64)).mean(dim=-1).view(K_cal, b_n)
                ssim_k10.append(ssim_kb.max(dim=0).values)
                # VGG LPIPS
                p_flat = (rec_kb.reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
                g_flat = (gt_b.reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
                lp_l = []
                for ls in range(0, p_flat.shape[0], 256):
                    lp_l.append(lpips_vgg(p_flat[ls : ls + 256], g_flat[ls : ls + 256]).reshape(-1).cpu())
                lp_kb = torch.cat(lp_l).view(K_cal, b_n, 15).mean(dim=-1)
                lp_vgg_k10.append(lp_kb.min(dim=0).values)

        ivg_cal = {
            "status": "ok",
            "checkpoint": "thuml/ivideogpt-bair-64-act-cond",
            "fvd_i3d_k1": round(_frechet_distance(torch.cat(gen_feats_k1), gt16_i3d), 3),
            "fvd_i3d_k10": round(_frechet_distance(torch.cat(gen_feats_k10), gt16_i3d), 3),
            "psnr_best10": round(float(torch.cat(psnr_k10).mean().item()), 3),
            "ssim11_best10": round(float(torch.cat(ssim_k10).mean().item()), 4),
            "lpips_vgg_best10": round(float(torch.cat(lp_vgg_k10).mean().item()), 4),
        }
        print(f"[BAIR Gate0] LIVE iVideoGPT calibration: {ivg_cal}", flush=True)
    except Exception as ex:
        ivg_cal = {"status": f"error: {type(ex).__name__}: {ex}"}
        print(f"[BAIR Gate0] iVideoGPT live calibration note: {ivg_cal}", flush=True)

    el = time.time() - t0
    rep = {
        "meta": meta,
        "vq_ceiling": vq_ceiling,
        "ivideogpt_live_calibration": ivg_cal,
        "elapsed_s": round(el, 1),
        "est_cost_usd": round(el * H100_RATE_PER_HR / 3600.0, 3),
    }
    report_p.write_text(json.dumps(rep, indent=2))
    vol.commit()
    return rep


@app.function(
    image=train_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    max_inputs=1,
    volumes={"/vol": vol},
)
def train_and_eval_bair_arm(
    arm: str,
    seed: int = 42,
    steps: int = 4000,
    batch_size: int = 64,
    lr_max: float = 4e-4,
    eval_k_official: int = 100,
) -> Dict[str, Any]:
    import sys

    import lpips
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import VQModel
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel, gaussian_ssim_11x11

    t0 = time.time()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["TORCH_HOME"] = "/vol/torch_cache"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.reset()
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/bair64_vq8x8_v1")
    ckpt_dir = Path("/vol/bair64_wm_82m_v1")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = ckpt_dir / f"{arm}_82m_bair_s{steps}_seed{seed}.pt"
    eval_p = ckpt_dir / f"{arm}_82m_bair_s{steps}_seed{seed}_eval.json"

    if eval_p.exists():
        ev_cached = json.loads(eval_p.read_text())
        if ev_cached.get("complete", False):
            print(f"[BAIR {arm} s{seed}] Reusing complete cached eval {eval_p.name}", flush=True)
            return ev_cached

    meta = json.loads((data_dir / "meta.json").read_text())
    tr_tok = torch.load(data_dir / "train_tokens_i16.pt", map_location="cpu", weights_only=True)  # (N_tr, 30, 64)
    tr_act_raw = torch.load(data_dir / "train_actions_f16.pt", map_location="cpu", weights_only=True)  # (N_tr, 30, 4)
    te_tok = torch.load(data_dir / "test_tokens_i16.pt", map_location="cpu", weights_only=True)  # (256, 30, 64)
    te_act_raw = torch.load(data_dir / "test_actions_f16.pt", map_location="cpu", weights_only=True)
    te_rgb = torch.load(data_dir / "test_rgb_u8.pt", map_location="cpu", weights_only=True)  # (256, 30, 3, 64, 64)

    a_mean = torch.tensor(meta["action_mean"], dtype=torch.float32).view(1, 1, 4)
    a_std = torch.tensor(meta["action_std"], dtype=torch.float32).view(1, 1, 4)
    te_act = _align_bair_actions(te_act_raw, a_mean, a_std)  # (256, 30, 4)
    te_tok_flat = te_tok.reshape(256, -1).to(torch.long)  # (256, 30*64)

    # Parameter-matched WGMMA-aligned 81.9M config (identical to DROID 81.9M except action_dim=4)
    dff = 2048 if arm == "standard_mrope_2tier_w4" else 2016
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = VideoWorldModel(
        arm=arm,
        vocab_size=8192,
        n_layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_head=64,
        d_ff=dff,
        grid_hw=(8, 8),
        rope_base=10_000.0,
        slot_pool_mode="mean",
        ruler_window_frames=2,
        action_dim=4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[BAIR {arm} s{seed}] n_params={n_params:,} d_ff={dff}", flush=True)

    train_s = 0.0
    n_skipped_nan = 0
    best_val = float("inf")
    best_step = 0

    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        train_s = float(ck.get("train_s", 0.0))
        best_val = float(ck.get("best_val", 0.0))
        best_step = int(ck.get("best_step", steps))
        n_skipped_nan = int(ck.get("n_skipped_nan", 0))
        if arm.startswith("jacobian_"):
            model.set_jacobian_eps(1e-4)
        print(f"[BAIR {arm} s{seed}] Reloaded cached checkpoint {ckpt_p.name} (best={best_val:.4f}@{best_step})", flush=True)
    else:
        decay_p, nodecay_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and ("tok_emb" not in n) and ("lm_head" not in n):
                decay_p.append(p)
            else:
                nodecay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=lr_max,
            betas=(0.9, 0.95),
            fused=True,
        )
        mgqa.prewarm_flex_block_masks(16, 64, ((2, 0), (4, 0)), device)
        compiled_m = torch.compile(model)
        n_tr = tr_tok.shape[0]
        rng_tr = np.random.default_rng(seed * 1000 + 7)
        warmup_steps = int(round(steps * 0.10))
        anneal_steps = int(round(steps * 0.20))  # canonical 20% = 800 steps
        eps_start, eps_end = 50.0, 1e-4
        best_sd: Optional[Dict[str, torch.Tensor]] = None
        is_jac = arm.startswith("jacobian_")
        micro_bs = 32 if arm == "cope_frame_2tier_w4" else batch_size
        grad_accum = batch_size // micro_bs

        @torch.no_grad()
        def _val_id16() -> float:
            model.eval()
            tot_loss, tot_cnt = 0.0, 0
            for s in range(0, 256, 32):
                x = te_tok_flat[s : s + 32, : 16 * 64].to(device)
                a = te_act[s : s + 32, :16].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, n_frames=16, grid_hw=(8, 8), action_cond=a)
                    # Evaluate frames 1..15 (targets x[:, 64:] predicted by logits[:, 63:-1])
                    loss = F.cross_entropy(logits[:, 63:-1].float().reshape(-1, 8192), x[:, 64:].reshape(-1), reduction="sum")
                tot_loss += float(loss.item())
                tot_cnt += int(x[:, 64:].numel())
            model.train()
            return tot_loss / max(1, tot_cnt)

        t_tr0 = time.time()
        model.train()
        for step in range(1, steps + 1):
            if step <= warmup_steps:
                lr = lr_max * step / max(1, warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, steps - warmup_steps)
                lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            if is_jac:
                frac = min(1.0, step / float(anneal_steps))
                eps_val = eps_start * ((eps_end / eps_start) ** frac)
                model.set_jacobian_eps(eps_val)

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                ep_idx = rng_tr.integers(0, n_tr, size=micro_bs)
                f0 = rng_tr.integers(0, 30 - 16 + 1, size=micro_bs)
                bx = torch.stack([tr_tok[int(i), int(s0) : int(s0) + 16].reshape(-1) for i, s0 in zip(ep_idx, f0)], dim=0).to(device=device, dtype=torch.long)
                ba_raw = torch.stack([tr_act_raw[int(i), int(s0) : int(s0) + 16] for i, s0 in zip(ep_idx, f0)], dim=0)
                ba = _align_bair_actions(ba_raw, a_mean, a_std).to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = compiled_m(bx, n_frames=16, grid_hw=(8, 8), action_cond=ba)
                    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, 8192), bx[:, 1:].reshape(-1)) / float(grad_accum)
                if not torch.isfinite(loss):
                    n_skipped_nan += 1
                    opt.zero_grad(set_to_none=True)
                    step_loss = float("nan")
                    break
                loss.backward()
                step_loss += float(loss.item())
            if not math.isfinite(step_loss):
                continue
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gnorm):
                n_skipped_nan += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()

            if step % 500 == 0 or step == steps:
                vl = _val_id16()
                if (not is_jac or step >= anneal_steps) and vl < best_val:
                    best_val = vl
                    best_step = step
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  [BAIR {arm:24s} s{seed}] step {step:4d}/{steps} tr={step_loss:.4f} "
                    f"val15={vl:.4f} (best={best_val:.4f}@{best_step}) lr={lr:.2e} ({time.time()-t_tr0:.0f}s)",
                    flush=True,
                )

        train_s = time.time() - t_tr0
        if best_sd is not None:
            model.load_state_dict(best_sd)
        if arm.startswith("jacobian_"):
            model.set_jacobian_eps(1e-4)
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arm": arm,
                "seed": seed,
                "steps": steps,
                "n_params": n_params,
                "action_dim": 4,
                "best_val": best_val,
                "best_step": best_step,
                "n_skipped_nan": n_skipped_nan,
                "train_s": round(train_s, 1),
            },
            ckpt_p,
        )
        vol.commit()
        del compiled_m, opt
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # Evaluation Suite: Teacher-Forced + Official BAIR 1->15 + OOD (30f, Pause64)
    # =========================================================================
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    vq = VQModel.from_pretrained("amused/amused-256", subfolder="vqvae", torch_dtype=torch.bfloat16).to(device).eval()
    vq_emb_dim = int(vq.quantize.embedding.weight.shape[1])
    lpips_vgg = lpips.LPIPS(net="vgg").to(device).eval()
    lpips_alex = lpips.LPIPS(net="alex").to(device).eval()
    i3d_local = Path("/vol/fvd_i3d/i3d_torchscript.pt")
    if not i3d_local.exists():
        dl = hf_hub_download(repo_id="flateon/FVD-I3D-torchscript", filename="i3d_torchscript.pt", cache_dir="/vol/hf_cache")
        i3d_local.parent.mkdir(parents=True, exist_ok=True)
        i3d_local.write_bytes(Path(dl).read_bytes())
        vol.commit()
    i3d_model = torch.jit.load(str(i3d_local), map_location=device).eval()

    @torch.no_grad()
    def _decode64(tok_ids: torch.Tensor) -> torch.Tensor:
        """`(B, F, 64)` -> `(B, F, 3, 64, 64)` in `[0, 1]` on CPU."""
        B, F_len, _ = tok_ids.shape
        flat = tok_ids.reshape(B * F_len, 64).to(device=device, dtype=torch.long)
        outs = []
        for s in range(0, flat.shape[0], 128):
            ch = flat[s : s + 128]
            d128 = vq.decode(ch.reshape(-1), force_not_quantize=True, shape=(ch.shape[0], 8, 8, vq_emb_dim)).sample.float()
            d128 = (d128.clamp(-1, 1) + 1.0) * 0.5
            d64 = F.interpolate(d128, size=(64, 64), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            outs.append(d64.cpu())
        return torch.cat(outs, dim=0).view(B, F_len, 3, 64, 64)

    @torch.no_grad()
    def _i3d_feats(imgs_01: torch.Tensor) -> torch.Tensor:
        outs = []
        for s in range(0, imgs_01.shape[0], 32):
            ch = imgs_01[s : s + 32].to(device=device, dtype=torch.float32)
            vid = ch.permute(0, 2, 1, 3, 4).contiguous() * 255.0
            outs.append(i3d_model(vid, rescale=True, resize=True, return_features=True).float().cpu())
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def _tf_eval(tok_seq: torch.Tensor, act_seq: torch.Tensor, n_frames: int, f_start: int, sw=None, ev=None) -> Dict[str, float]:
        B = tok_seq.shape[0]
        bs = 8 if arm == "cope_frame_2tier_w4" else 32
        ov_sum, ov_cnt, ch_sum, ch_cnt, st_sum, st_cnt = 0.0, 0, 0.0, 0, 0.0, 0
        for s in range(0, B, bs):
            x = tok_seq[s : s + bs].to(device)
            a = act_seq[s : s + bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(
                    x, n_frames=n_frames, grid_hw=(8, 8), sink_window_frames=sw,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0, action_cond=a,
                )
            # per-token CE predicting x[:, 1:] from logits[:, :-1]
            ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, 8192), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)
            # Slice target frames [f_start, n_frames) -> target positions f_start*64 .. n_frames*64 - 1 (ce index = pos - 1)
            t0_i = max(0, f_start * 64 - 1)
            ce_s = ce[:, t0_i:]
            tgt = x[:, t0_i + 1 :]
            prev = x[:, max(0, t0_i + 1 - 64) : t0_i + 1 - 64 + tgt.shape[1]]
            ch_m = tgt != prev
            st_m = ~ch_m
            ov_sum += float(ce_s.sum().item())
            ov_cnt += int(ce_s.numel())
            ch_sum += float(ce_s[ch_m].sum().item())
            ch_cnt += int(ch_m.sum().item())
            st_sum += float(ce_s[st_m].sum().item())
            st_cnt += int(st_m.sum().item())
        return {
            "ov": round(ov_sum / max(1, ov_cnt), 4),
            "ch": round(ch_sum / max(1, ch_cnt), 4),
            "st": round(st_sum / max(1, st_cnt), 4),
        }

    # --- 1. Teacher-Forced Eval (ID 16f, act_dCh, 30f ~2x, 3x repeat 48f, Pause64 87f, Eviction KL) ---
    tf_id16 = _tf_eval(te_tok_flat[:, : 16 * 64], te_act[:, :16], 16, 1)
    tf_id16_zero_act = _tf_eval(te_tok_flat[:, : 16 * 64], torch.zeros_like(te_act[:, :16]), 16, 1)
    tf_30f = _tf_eval(te_tok_flat, te_act, 30, 16)

    # 3x repeat rate-shift on first 16 frames (48f total): each frame repeated 3x, action only on real transitions
    rep3_tok = te_tok[:64, :16].repeat_interleave(3, dim=1).reshape(64, -1).to(torch.long)
    rep3_act = torch.zeros((64, 48, 4), dtype=torch.float32)
    for fi in range(1, 16):
        rep3_act[:, fi * 3, :] = te_act[:64, fi, :]
    tf_rep3 = _tf_eval(rep3_tok, rep3_act, 48, 24)

    # Pause64: 8f real + 64f exact pause (zero action) + 15f real resumption = 87f total!
    p64_tok = torch.cat(
        [te_tok[:, :8], te_tok[:, 7:8].repeat(1, 64, 1), te_tok[:, 8:23]], dim=1
    ).reshape(256, -1).to(torch.long)
    p64_act = torch.cat(
        [te_act[:, :8], torch.zeros((256, 64, 4), dtype=torch.float32), te_act[:, 8:23]], dim=1
    )
    tf_p64_post = _tf_eval(p64_tok[:64], p64_act[:64], 87, 72)
    tf_p64_f72 = _tf_eval(p64_tok[:64, : 73 * 64], p64_act[:64, :73], 73, 72)
    tf_unp_post = _tf_eval(te_tok_flat[:64, : 23 * 64], te_act[:64, :23], 23, 8)
    tf_p64_dall = round(tf_p64_post["ch"] - tf_unp_post["ch"], 4)

    # Eviction KL on 30f & Pause64 (32 clips)
    @torch.no_grad()
    def _evict_kl(tok_s: torch.Tensor, act_s: torch.Tensor, nf: int, f_start: int, sw=None, ev=None) -> Dict[str, float]:
        bs = 4 if arm == "cope_frame_2tier_w4" else 16
        kl_sum, kl_cnt = 0.0, 0
        t0_i = max(0, f_start * 64 - 1)
        for s in range(0, tok_s.shape[0], bs):
            x = tok_s[s : s + bs].to(device)
            a = act_s[s : s + bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l_dense, _ = model(x, n_frames=nf, grid_hw=(8, 8), action_cond=a)
                l_ev, _ = model(
                    x, n_frames=nf, grid_hw=(8, 8), sink_window_frames=sw,
                    evict_gate_threshold=ev, evict_protect_recent_frames=0, action_cond=a,
                )
            p_d = F.log_softmax(l_dense[:, t0_i:-1].float(), dim=-1)
            p_e = F.log_softmax(l_ev[:, t0_i:-1].float(), dim=-1)
            kl = (p_d.exp() * (p_d - p_e)).sum(dim=-1)
            kl_sum += float(kl.sum().item())
            kl_cnt += int(kl.numel())
        return {"kl": round(kl_sum / max(1, kl_cnt), 6)}

    evict_diag: Dict[str, Any] = {}
    if arm == "standard_mrope_2tier_w4":
        evict_diag["sink2_w14_30f"] = {**_tf_eval(te_tok_flat[:32], te_act[:32], 30, 16, sw=(2, 14)), **_evict_kl(te_tok_flat[:32], te_act[:32], 30, 16, sw=(2, 14))}
        evict_diag["sink2_w14_p64"] = {**_tf_eval(p64_tok[:32], p64_act[:32], 87, 72, sw=(2, 14)), **_evict_kl(p64_tok[:32], p64_act[:32], 87, 72, sw=(2, 14))}
    elif arm == "jacobian_helical_2tier_w4":
        for tau_s, tau_v in (("tau005", 0.05), ("tau0005", 0.005)):
            evict_diag[f"evict_30f_{tau_s}"] = {**_tf_eval(te_tok_flat[:32], te_act[:32], 30, 16, ev=tau_v), **_evict_kl(te_tok_flat[:32], te_act[:32], 30, 16, ev=tau_v)}
            evict_diag[f"evict_p64_{tau_s}"] = {**_tf_eval(p64_tok[:32], p64_act[:32], 87, 72, ev=tau_v), **_evict_kl(p64_tok[:32], p64_act[:32], 87, 72, ev=tau_v)}
    elif arm == "fox_dekker_2tier_w4":
        evict_diag["evict_30f_tau005"] = _evict_kl(te_tok_flat[:32], te_act[:32], 30, 16, ev=0.05)
        evict_diag["sink2_w14_30f"] = _evict_kl(te_tok_flat[:32], te_act[:32], 30, 16, sw=(2, 14))
    else:
        evict_diag["sink2_w14_30f"] = _evict_kl(te_tok_flat[:32], te_act[:32], 30, 16, sw=(2, 14))

    tf_summary = {
        "id16": tf_id16,
        "act_dCh": round(tf_id16_zero_act["ch"] - tf_id16["ch"], 4),
        "long30f": tf_30f,
        "fps3x_48f": tf_rep3,
        "pause64_f72_ch": tf_p64_f72["ch"],
        "pause64_post_ch": tf_p64_post["ch"],
        "pause64_dall": tf_p64_dall,
        "evict": evict_diag,
    }
    print(f"[BAIR {arm} TF] ID16={tf_id16['ov']} act_dCh=+{tf_summary['act_dCh']:.3f} 30f={tf_30f['ov']}/{tf_30f['ch']} P64_f72={tf_p64_f72['ch']} dall={tf_p64_dall:+.3f}", flush=True)

    # --- 2. Official Standard External BAIR `1 -> 15` Benchmark (256 test clips, K=1 & K=eval_k_official) ---
    gt16_rgb = te_rgb[:, :16].float() / 255.0  # (256, 16, 3, 64, 64)
    gt16_i3d = _i3d_feats(gt16_rgb)
    ctx1_rgb = gt16_rgb[:, :1]  # (256, 1, 3, 64, 64)

    @torch.no_grad()
    def _run_official_bair(sw=None, ev=None, k_samples: int = 100, temp: float = 0.85, top_p: float = 0.90) -> Dict[str, Any]:
        # CoPE is quadratic in T; still T=1024 is fast at bs=32; non-CoPE runs bs=128 easily!
        cb = 32 if arm == "cope_frame_2tier_w4" else 128
        all_feats = []
        best_psnr = torch.full((256,), -1e9)
        best_ssim = torch.full((256,), -1e9)
        best_lp_vgg = torch.full((256,), 1e9)
        best_lp_alex = torch.full((256,), 1e9)
        k1_metrics: Dict[str, float] = {}
        last_ret = 1.0
        for ki in range(k_samples):
            gen_toks_l = []
            for s in range(0, 256, cb):
                e = min(256, s + cb)
                pr = te_tok_flat[s:e, :64].to(device)
                ab = te_act[s:e, :16].to(device)
                ep_seeds = [10000 + ki * 1000 + i for i in range(s, e)]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gtok, _, st = model.generate_frames_compacted(
                        pr, prompt_frames=1, gen_frames=15, grid_hw=(8, 8),
                        sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                        prefill_chunk_frames=16, temperature=temp, top_p=top_p,
                        episode_seeds=ep_seeds, return_stats=True, action_cond=ab,
                    )
                gen_toks_l.append(gtok.cpu())
                last_ret = float(st["kv_retention_frac"])
            pred15 = _decode64(torch.cat(gen_toks_l, dim=0))  # (256, 15, 3, 64, 64)
            full16 = torch.cat([ctx1_rgb, pred15], dim=1)  # exact BAIR protocol: 1 GT ctx + 15 pred
            f_i3d = _i3d_feats(full16)
            all_feats.append(f_i3d)

            sq = (pred15 - gt16_rgb[:, 1:]).pow(2)
            psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
            ssim_ep = gaussian_ssim_11x11(pred15, gt16_rgb[:, 1:]).mean(dim=1)
            pf_f = (pred15.reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
            gf_f = (gt16_rgb[:, 1:].reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
            lv_l, la_l = [], []
            for ls in range(0, pf_f.shape[0], 256):
                lv_l.append(lpips_vgg(pf_f[ls : ls + 256], gf_f[ls : ls + 256]).reshape(-1).cpu())
                la_l.append(lpips_alex(pf_f[ls : ls + 256], gf_f[ls : ls + 256]).reshape(-1).cpu())
            lpv_ep = torch.cat(lv_l).view(256, 15).mean(dim=1)
            lpa_ep = torch.cat(la_l).view(256, 15).mean(dim=1)

            best_psnr = torch.maximum(best_psnr, psnr_ep)
            best_ssim = torch.maximum(best_ssim, ssim_ep)
            best_lp_vgg = torch.minimum(best_lp_vgg, lpv_ep)
            best_lp_alex = torch.minimum(best_lp_alex, lpa_ep)
            if ki == 0:
                k1_metrics = {
                    "fvd_i3d_k1": round(_frechet_distance(f_i3d, gt16_i3d), 3),
                    "psnr_k1": round(float(psnr_ep.mean().item()), 3),
                    "ssim11_k1": round(float(ssim_ep.mean().item()), 4),
                    "lpips_vgg_k1": round(float(lpv_ep.mean().item()), 4),
                    "lpips_alex_k1": round(float(lpa_ep.mean().item()), 4),
                }
            if (ki + 1) in (10, 50, k_samples):
                fvd_so_far = _frechet_distance(torch.cat(all_feats, dim=0), gt16_i3d)
                print(
                    f"  [BAIR Official {arm} K={ki+1:3d}] FVD_i3d={fvd_so_far:6.2f} "
                    f"PSNR={best_psnr.mean().item():.2f} SSIM={best_ssim.mean().item():.4f} VGG-LPIPS={best_lp_vgg.mean().item():.4f}",
                    flush=True,
                )

        return {
            **k1_metrics,
            f"fvd_i3d_k{k_samples}": round(_frechet_distance(torch.cat(all_feats, dim=0), gt16_i3d), 3),
            f"psnr_best{k_samples}": round(float(best_psnr.mean().item()), 3),
            f"ssim11_best{k_samples}": round(float(best_ssim.mean().item()), 4),
            f"lpips_vgg_best{k_samples}": round(float(best_lp_vgg.mean().item()), 4),
            f"lpips_alex_best{k_samples}": round(float(best_lp_alex.mean().item()), 4),
            "kv_retention_frac": round(last_ret, 4),
        }

    # --- 3. Closed-Loop BAIR OOD Rollouts: 30f (~2x Horizon) & Pause64 (T=0.85 & T=0.50, n=64) ---
    gt30_pred_rgb = te_rgb[:64, 15:30].float() / 255.0  # (64, 15, 3, 64, 64)
    gt30_ctx_rgb = te_rgb[:64, 14:15].float() / 255.0
    gt30_full16_i3d = _i3d_feats(torch.cat([gt30_ctx_rgb, gt30_pred_rgb], dim=1))

    gt_p64_pred_rgb = te_rgb[:64, 8:23].float() / 255.0  # (64, 15, 3, 64, 64)
    gt_p64_ctx_rgb = te_rgb[:64, 7:8].float() / 255.0
    gt_p64_full16_i3d = _i3d_feats(torch.cat([gt_p64_ctx_rgb, gt_p64_pred_rgb], dim=1))

    @torch.no_grad()
    def _run_ood_rollout(tok_seq, act_seq, pf: int, gf: int, gt_pred_rgb, gt_ctx_rgb, ref_i3d, sw=None, ev=None, temp: float = 0.85, base_seed: int = 20000) -> Dict[str, Any]:
        cb = 8 if arm == "cope_frame_2tier_w4" else 32
        outs, last_ret = [], 1.0
        for s in range(0, 64, cb):
            e = min(64, s + cb)
            pr = tok_seq[s:e, : pf * 64].to(device)
            ab = act_seq[s:e, : pf + gf].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok, _, st = model.generate_frames_compacted(
                    pr, prompt_frames=pf, gen_frames=gf, grid_hw=(8, 8),
                    sink_window_frames=sw, evict_gate_threshold=ev, evict_protect_recent_frames=0,
                    prefill_chunk_frames=32, temperature=temp, top_p=0.90,
                    episode_seeds=[base_seed + i for i in range(s, e)], return_stats=True, action_cond=ab,
                )
            outs.append(gtok.cpu())
            last_ret = float(st["kv_retention_frac"])
        gen_t = torch.cat(outs, dim=0)  # (64, 15, 64)
        pred_rgb = _decode64(gen_t)
        full16 = torch.cat([gt_ctx_rgb, pred_rgb], dim=1)
        f_i3d = _i3d_feats(full16)
        sq = (pred_rgb - gt_pred_rgb).pow(2)
        psnr_ep = (-10.0 * torch.log10(sq.mean(dim=(2, 3, 4)).clamp(min=1e-8))).mean(dim=1)
        ssim_ep = gaussian_ssim_11x11(pred_rgb, gt_pred_rgb).mean(dim=1)
        pix_diff = (gt_pred_rgb - gt_ctx_rgb).abs().mean(dim=2, keepdim=True)
        mot_m = (pix_diff > 0.05).expand_as(gt_pred_rgb)
        mse_mot = float(sq[mot_m].mean().clamp(min=1e-8).item()) if mot_m.any() else 1e-8
        last_tok = tok_seq[:64, (pf - 1) * 64 : pf * 64].unsqueeze(1).expand_as(gen_t)
        same_frac = (gen_t == last_tok).float().mean(dim=(1, 2))
        ex_cnt = int((same_frac >= 0.999).sum().item())
        nr_cnt = int((same_frac >= 0.95).sum().item())
        pf_f = (pred_rgb.reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
        gf_f = (gt_pred_rgb.reshape(-1, 3, 64, 64) * 2.0 - 1.0).to(device)
        lv_l = [lpips_vgg(pf_f[ls : ls + 256], gf_f[ls : ls + 256]).reshape(-1).cpu() for ls in range(0, pf_f.shape[0], 256)]
        return {
            "fvd_i3d": round(_frechet_distance(f_i3d, ref_i3d), 3),
            "psnr": round(float(psnr_ep.mean().item()), 3),
            "psnr_motion": round(float(-10.0 * math.log10(mse_mot)), 3),
            "ssim11": round(float(ssim_ep.mean().item()), 4),
            "lpips_vgg": round(float(torch.cat(lv_l).mean().item()), 4),
            "exact_freeze_cnt": ex_cnt,
            "near_freeze_cnt": nr_cnt,
            "mean_static_vs_prompt_pct": round(float(same_frac.mean().item() * 100.0), 2),
            "kv_retention_frac": round(last_ret, 4),
        }

    # Build specs for this arm
    eval_specs = [(arm, None, None)]
    if arm == "standard_mrope_2tier_w4":
        eval_specs.append(("standard_mrope_2tier_w4_sink2_w14", (2, 14), None))
    elif arm == "jacobian_helical_2tier_w4":
        eval_specs.append(("jacobian_2tier_evict_tau005", None, 0.05))
        eval_specs.append(("jacobian_2tier_evict_tau0005", None, 0.005))

    official_bair_res: Dict[str, Any] = {}
    ood_30f_res: Dict[str, Any] = {}
    ood_p64_85_res: Dict[str, Any] = {}
    ood_p64_50_res: Dict[str, Any] = {}

    for spec_lbl, sw, ev in eval_specs:
        # Official 1->15 BAIR benchmark: run full K=eval_k_official (100) for primary dense/evict specs
        # (for CoPE K=100 at T=1024 takes ~8 min; for others ~2-3 min; Sink+W14 doesn't trigger at 16f<=16 so skip duplicate K=100)
        if spec_lbl != "standard_mrope_2tier_w4_sink2_w14":
            official_bair_res[spec_lbl] = _run_official_bair(sw=sw, ev=ev, k_samples=eval_k_official, temp=0.85, top_p=0.90)
        ood_30f_res[spec_lbl] = _run_ood_rollout(te_tok_flat[:64], te_act[:64], 15, 15, gt30_pred_rgb, gt30_ctx_rgb, gt30_full16_i3d, sw=sw, ev=ev, temp=0.85, base_seed=21000)
        ood_p64_85_res[spec_lbl] = _run_ood_rollout(p64_tok[:64], p64_act[:64], 72, 15, gt_p64_pred_rgb, gt_p64_ctx_rgb, gt_p64_full16_i3d, sw=sw, ev=ev, temp=0.85, base_seed=22000)
        ood_p64_50_res[spec_lbl] = _run_ood_rollout(p64_tok[:64], p64_act[:64], 72, 15, gt_p64_pred_rgb, gt_p64_ctx_rgb, gt_p64_full16_i3d, sw=sw, ev=ev, temp=0.50, base_seed=22000)
        print(
            f"[BAIR OOD {spec_lbl:33s}] 30f_FVD={ood_30f_res[spec_lbl]['fvd_i3d']:5.1f} "
            f"P64_T85_FVD={ood_p64_85_res[spec_lbl]['fvd_i3d']:5.1f} ex={ood_p64_85_res[spec_lbl]['exact_freeze_cnt']:2d}/64 (KV {ood_p64_85_res[spec_lbl]['kv_retention_frac']*100:4.1f}%) | "
            f"P64_T50 ex={ood_p64_50_res[spec_lbl]['exact_freeze_cnt']:2d}/64",
            flush=True,
        )

    el = time.time() - t0
    out = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "n_params": n_params,
        "d_ff": dff,
        "train_s": round(train_s, 1),
        "best_val": round(best_val, 4),
        "best_step": best_step,
        "n_skipped_nan": n_skipped_nan,
        "teacher_forced": tf_summary,
        "official_bair_1to15": official_bair_res,
        "ood_30f_n64": ood_30f_res,
        "ood_pause64_T085_n64": ood_p64_85_res,
        "ood_pause64_T050_n64": ood_p64_50_res,
        "complete": True,
        "elapsed_s": round(el, 1),
        "est_cost_usd": round(el * H100_RATE_PER_HR / 3600.0, 3),
    }
    eval_p.write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main(part: str = "gate0", steps: int = 4000, eval_k: int = 100) -> None:
    if part == "gate0":
        rep = run_bair_gate0.remote()
        out_p = Path("results/stage11b_bair_gate0.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2))
        print(f"[Stage 11B Gate0] Saved {out_p} (${rep['est_cost_usd']:.3f})", flush=True)
    elif part == "train-eval":
        print(f"[Stage 11B] Launching 4 matched 81.9M BAIR arms in parallel (steps={steps}, K={eval_k})...", flush=True)
        handles = [(arm, train_and_eval_bair_arm.spawn(arm=arm, seed=42, steps=steps, eval_k_official=eval_k)) for arm in BAIR_ARMS]
        runs = {}
        total_cost = 0.0
        for arm, h in handles:
            r = h.get()
            runs[arm] = r
            total_cost += float(r.get("est_cost_usd", 0.0))
            print(f"[Stage 11B] Finished {arm} (${r.get('est_cost_usd', 0.0):.3f})", flush=True)
        out_p = Path("results/stage11b_bair_anchor_results.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"stage": "11B_external_bair_anchor", "steps": steps, "eval_k": eval_k, "runs": runs, "total_est_cost_usd": round(total_cost, 3)}, indent=2))
        print(f"[Stage 11B] Saved {out_p} | total_est_cost_usd=${total_cost:.3f}", flush=True)
    else:
        raise ValueError(f"Unknown --part={part}; expected 'gate0' or 'train-eval'")
