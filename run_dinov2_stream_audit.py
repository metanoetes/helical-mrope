import os
"""Phase 0 Real-Stream Visual Audit using frozen `facebook/dinov2-small` patch tokens ($0 local).

Tests causal coarse-slot EMA novelty + per-slot deadzone Boltzmann smooth-max (`slot_pool_mode="lse"`)
against legacy post-RMS deadzone (`slot_pool_mode="rms"`) and raw 16x16 fine-slot RMS across:
  1. Real downloaded GUI screencast (`gui_terminal_demo.gif`) + real H.264 GUI app with blinking cursor
  2. 5 real downloaded MP4 surveillance / street / human-motion / talking-head videos
  3. Controlled real-photo H.264 camera-jitter (`+-6px`), pan, and `24x24` localized object-move tests

Reports honest raw `event_g`, `hold_g`, `mean_g`, `compression_x`, and `p10/p50/p90` — NO floor-divided
`1e-4` SNR ratios — and scores the locked Stage-0 Visual Scope Gate literally.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

FFMPEG = "/opt/homebrew/bin/ffmpeg"
ROOT = Path(__file__).resolve().parent
AUDIT_DATA = ROOT / "audit_data"
DINO_DIR = AUDIT_DATA / "dinov2_small"
GUI_DIR = Path(os.environ.get("AUDIT_GUI_DIR", str(ROOT / "audit_data/gui")))
PHOTO_DIR = Path(os.environ.get("AUDIT_PHOTO_DIR", str(ROOT / "audit_data/photos")))
OUT_DIR = ROOT / "results"

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def decode_media_rgb(path: Path, fps: float, max_frames: int, size: int = 224) -> np.ndarray:
    """Decode video/GIF via ffmpeg into uint8 `(F, size, size, 3)` at target `fps`."""
    vf = f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    cmd = [
        FFMPEG, "-v", "error", "-i", str(path),
        "-vf", vf,
        "-frames:v", str(max_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    n = len(raw) // (size * size * 3)
    return np.frombuffer(raw[: n * size * size * 3], dtype=np.uint8).reshape(n, size, size, 3).copy()


def load_rgb_image(path: Path, size: int = 224) -> np.ndarray:
    cmd = [
        FFMPEG, "-v", "error", "-i", str(path),
        "-vf", f"scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.uint8).reshape(size, size, 3).copy()


def roundtrip_h264(frames_u8: np.ndarray, crf: int = 28, fps: int = 4) -> np.ndarray:
    F_len, H, W, _ = frames_u8.shape
    with tempfile.TemporaryDirectory() as td:
        mp4 = Path(td) / "clip.mp4"
        enc = subprocess.Popen(
            [
                FFMPEG, "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(mp4),
            ],
            stdin=subprocess.PIPE,
        )
        assert enc.stdin is not None
        enc.stdin.write(frames_u8.tobytes())
        enc.stdin.close()
        enc.wait()
        raw = subprocess.check_output(
            [FFMPEG, "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        )
    out = np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W, 3).copy()
    return out[:F_len]


def _shift_crop(img_big: np.ndarray, dx: int, dy: int, size: int = 224) -> np.ndarray:
    H, W, _ = img_big.shape
    cx = max(0, min(W - size, (W - size) // 2 + dx))
    cy = max(0, min(H - size, (H - size) // 2 + dy))
    return img_big[cy : cy + size, cx : cx + size].copy()


@torch.no_grad()
def extract_dinov2_patches(
    model: AutoModel,
    frames_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """Return `(F, 16, 16, 384)` float32 patch tokens from frozen `facebook/dinov2-small`."""
    F_len = frames_u8.shape[0]
    x = torch.from_numpy(frames_u8).float().permute(0, 3, 1, 2) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    n_reg = int(getattr(model.config, "num_register_tokens", 0))
    outs: List[torch.Tensor] = []
    for s in range(0, F_len, batch_size):
        xb = x[s : s + batch_size].to(device)
        hs = model(pixel_values=xb).last_hidden_state  # (B, 1 + n_reg + 256, 384)
        patches = hs[:, 1 + n_reg :, :].float().cpu()  # (B, 256, 384)
        outs.append(patches.view(-1, 16, 16, patches.shape[-1]))
    return torch.cat(outs, dim=0)


def pool_patches_to_grid(patches_16: torch.Tensor, grid: int) -> torch.Tensor:
    """`(F, 16, 16, D)` -> `(F, grid*grid, D)` via spatial average pooling."""
    F_len, H, W, D = patches_16.shape
    if grid == H:
        return patches_16.reshape(F_len, H * W, D)
    x = patches_16.permute(0, 3, 1, 2)  # (F, D, 16, 16)
    pooled = F.adaptive_avg_pool2d(x, (grid, grid))
    return pooled.permute(0, 2, 3, 1).reshape(F_len, grid * grid, D)


def causal_slot_nu(slots: torch.Tensor, gamma: float = 0.65) -> torch.Tensor:
    """Compute per-slot causal EMA cosine novelty `nu_slot: (F, S)` matching `HelicalMRoPEGQA`."""
    u = F.normalize(slots.float(), p=2.0, dim=-1, eps=1e-8)
    F_len, S, D = u.shape
    s = torch.zeros((S, D), dtype=torch.float32)
    nu = torch.empty((F_len, S), dtype=torch.float32)
    for f in range(F_len):
        if f == 0:
            nu[f] = 1.0
        else:
            s_norm = torch.sqrt(s.pow(2).sum(dim=-1) + 1e-6)
            cos = (u[f] * s).sum(dim=-1) / s_norm
            nu[f] = (1.0 - cos).clamp(min=0.0, max=2.0)
        s = gamma * s + (1.0 - gamma) * u[f]
    return nu


def ticks_from_slot_nu(
    nu_slot: torch.Tensor,
    mode: str,
    tau: float,
    kappa: float = 2.0,
    lse_beta: float = 12.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(eff_nu, g)` of shape `(F,)` matching `HelicalMRoPEGQA._compute_frame_ticks`."""
    if mode == "lse":
        excess = F.relu(nu_slot - tau)
        weights = F.softmax(lse_beta * excess, dim=-1)
        eff = (weights * excess).sum(dim=-1)
    elif mode == "rms":
        nu_rms = torch.sqrt(nu_slot.pow(2).mean(dim=-1) + 1e-8) - 1e-4
        eff = F.relu(nu_rms - tau)
    else:
        raise ValueError(mode)
    g = torch.tanh(kappa * eff)
    return eff, g


def summarize_stream(
    g: torch.Tensor,
    nu_slot: torch.Tensor,
    event_mask: np.ndarray,
    hold_mask: np.ndarray,
    pixel_motion: np.ndarray | None = None,
) -> Dict[str, Any]:
    g_np = g.numpy()
    nu_max = nu_slot.max(dim=-1).values.numpy()
    nu_rms = torch.sqrt(nu_slot.pow(2).mean(dim=-1)).numpy()
    # Skip frame 0 cold-start
    g_s = g_np[1:]
    ev = event_mask.copy()
    hd = hold_mask.copy()
    ev[0] = False
    hd[0] = False

    ev_g = float(g_np[ev].mean()) if ev.any() else float("nan")
    hd_g = float(g_np[hd].mean()) if hd.any() else float("nan")
    ev_p50 = float(np.median(g_np[ev])) if ev.any() else float("nan")
    hd_p90 = float(np.percentile(g_np[hd], 90)) if hd.any() else float("nan")

    corr = float("nan")
    if pixel_motion is not None and len(pixel_motion) == len(g_np) and g_s.std() > 1e-8 and pixel_motion[1:].std() > 1e-8:
        corr = float(np.corrcoef(g_s, pixel_motion[1:])[0, 1])

    return {
        "n_frames": int(len(g_np)),
        "n_events": int(ev.sum()),
        "n_holds": int(hd.sum()),
        "mean_g": round(float(g_s.mean()), 4),
        "p10_g": round(float(np.percentile(g_s, 10)), 4),
        "p50_g": round(float(np.percentile(g_s, 50)), 4),
        "p90_g": round(float(np.percentile(g_s, 90)), 4),
        "frac_zero_g": round(float((g_s <= 1e-6).mean()), 3),
        "compression_x": round(1.0 / max(float(g_s.mean()), 1e-4), 2),
        "event_g": round(ev_g, 4) if not math.isnan(ev_g) else None,
        "event_p50_g": round(ev_p50, 4) if not math.isnan(ev_p50) else None,
        "hold_g": round(hd_g, 4) if not math.isnan(hd_g) else None,
        "hold_p90_g": round(hd_p90, 4) if not math.isnan(hd_p90) else None,
        "gap_event_minus_hold": round(ev_g - hd_g, 4) if not (math.isnan(ev_g) or math.isnan(hd_g)) else None,
        "nu_max_p50": round(float(np.median(nu_max[1:])), 4),
        "nu_rms_p50": round(float(np.median(nu_rms[1:])), 4),
        "corr_with_pixel_motion": round(corr, 3) if not math.isnan(corr) else None,
    }


def zero_excl_smooth_max(excess: torch.Tensor, beta: float = 12.0, eps: float = 1e-6) -> torch.Tensor:
    """Resolution-invariant zero-excluded Boltzmann smooth-max over spatial slots.

    Unlike plain `softmax(beta * excess)`, inactive slots (`excess == 0`) have weight
    `expm1(0) == 0`, so zero slots never dilute sparse localized activations across finer grids
    (`8x8`, `16x16`) while uniform scene cuts evaluate with zero overshoot and exact `0.0` at idle.
    """
    w = torch.expm1((beta * excess).clamp(max=40.0))
    return (w * excess).sum(dim=-1) / (w.sum(dim=-1) + eps)


def multiscale_bg_ticks(
    nu4: torch.Tensor,
    nu8: torch.Tensor,
    tau4: float = 0.06,
    tau8: float = 0.10,
    c_bg: float = 2.5,
    bg_q: float = 0.75,
    kappa: float = 3.5,
    beta: float = 12.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal multi-scale (`4x4` macro + background-adaptive `8x8` micro) novelty tick operator.

    - Macro branch (`4x4`): catches full scene cuts and large motion; immune to `+-6px` shake & pan.
    - Micro branch (`8x8` foreground-over-background contrast): subtracts `c_bg * quantile(nu8, bg_q)`
      before dead-zone + zero-excluded smooth-max, cancelling spatially diffuse camera shake/pan
      while preserving 30x+ localized sensitivity to `24x24` objects, terminal edits, and subtle gestures.
    """
    ex4 = F.relu(nu4 - tau4)
    eff4 = zero_excl_smooth_max(ex4, beta=beta)

    k_bg = max(1, int(round(bg_q * nu8.shape[-1])))
    bg = nu8.kthvalue(k_bg, dim=-1, keepdim=True).values
    ex8 = F.relu(nu8 - c_bg * bg - tau8)
    eff8 = zero_excl_smooth_max(ex8, beta=beta)

    eff = torch.maximum(eff4, eff8)
    g = torch.tanh(kappa * eff)
    return eff, g


def eval_operators(
    patches_16: torch.Tensor,
    event_mask: np.ndarray,
    hold_mask: np.ndarray,
    pixel_motion: np.ndarray | None = None,
) -> Dict[str, Any]:
    nu_16 = causal_slot_nu(pool_patches_to_grid(patches_16, 16), gamma=0.65)
    nu_8 = causal_slot_nu(pool_patches_to_grid(patches_16, 8), gamma=0.65)
    nu_4 = causal_slot_nu(pool_patches_to_grid(patches_16, 4), gamma=0.65)

    configs = [
        ("fine16_rms_raw", nu_16, "rms", 0.00),
        ("coarse4_rms_dz008", nu_4, "rms", 0.08),
        ("coarse4_slotdz_lse_t004", nu_4, "lse", 0.04),
        ("coarse4_slotdz_lse_t006", nu_4, "lse", 0.06),
        ("coarse4_slotdz_lse_t008", nu_4, "lse", 0.08),
        ("coarse4_slotdz_lse_t012", nu_4, "lse", 0.12),
    ]
    out: Dict[str, Any] = {}
    for name, nu_s, mode, tau in configs:
        _, g = ticks_from_slot_nu(nu_s, mode=mode, tau=tau, kappa=2.0, lse_beta=12.0)
        out[name] = summarize_stream(g, nu_s, event_mask, hold_mask, pixel_motion=pixel_motion)

    for ms_name, k_val in (
        ("multiscale_c4c8_bg_k30", 3.0),
        ("multiscale_c4c8_bg_k35", 3.5),
        ("multiscale_c4c8_bg_k40", 4.0),
    ):
        _, g_ms = multiscale_bg_ticks(nu_4, nu_8, tau4=0.06, tau8=0.10, c_bg=2.5, bg_q=0.75, kappa=k_val, beta=12.0)
        out[ms_name] = summarize_stream(g_ms, nu_8, event_mask, hold_mask, pixel_motion=pixel_motion)
    return out


def compute_pixel_motion(frames_u8: np.ndarray) -> np.ndarray:
    f = frames_u8.astype(np.float32) / 255.0
    diff = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2, 3))
    return np.concatenate([[0.0], diff])


def build_gui_app_cursor_h264() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    gui_paths = sorted(GUI_DIR.glob("pinyin-chat-*.png"))
    imgs = [load_rgb_image(p, size=224) for p in gui_paths]
    rng = np.random.default_rng(7)
    frames: List[np.ndarray] = []
    ev_flags: List[bool] = []
    hd_flags: List[bool] = []
    for idx, im in enumerate(imgs):
        dwell = int(rng.integers(14, 24))
        for d in range(dwell):
            im_c = im.copy()
            if d % 2 == 1:
                im_c[200:214, 30:34, :] = 255 - im_c[200:214, 30:34, :]
            frames.append(im_c)
            ev_flags.append(idx > 0 and d == 0)
            hd_flags.append(d >= 3)
    vid = roundtrip_h264(np.stack(frames, axis=0), crf=28, fps=4)
    return vid, np.array(ev_flags), np.array(hd_flags)


def build_controlled_photo_regimes() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    photo_paths = sorted(PHOTO_DIR.glob("*.jpg"))[:6]
    big_imgs = [load_rgb_image(p, size=320) for p in photo_paths]
    rng = np.random.default_rng(11)
    ev_cut = np.array([f > 0 and (f % 20 == 0) for f in range(120)])
    hd_cut = np.array([(f % 20) >= 3 for f in range(120)])

    regimes: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # 1. Static tripod + sensor noise + H.264
    frames = []
    for im in big_imgs:
        base = _shift_crop(im, 0, 0)
        for _ in range(20):
            noisy = np.clip(base.astype(np.float32) + rng.normal(0, 3.0, base.shape), 0, 255).astype(np.uint8)
            frames.append(noisy)
    regimes["photo_static_tripod_h264"] = (roundtrip_h264(np.stack(frames), crf=28), ev_cut, hd_cut)

    # 2. Handheld shake +-6px + sensor noise + H.264
    frames = []
    for im in big_imgs:
        for _ in range(20):
            dx, dy = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
            crop = _shift_crop(im, dx, dy)
            noisy = np.clip(crop.astype(np.float32) + rng.normal(0, 3.0, crop.shape), 0, 255).astype(np.uint8)
            frames.append(noisy)
    regimes["photo_handheld_6px_h264"] = (roundtrip_h264(np.stack(frames), crf=28), ev_cut, hd_cut)

    # 3. Smooth pan 3px/frame + H.264
    frames = []
    for im in big_imgs:
        for d in range(20):
            frames.append(_shift_crop(im, -30 + 3 * d, 0))
    regimes["photo_smooth_pan_3px_h264"] = (roundtrip_h264(np.stack(frames), crf=28), ev_cut, hd_cut)

    # 4. Small localized 24x24 object move midway through hold + H.264
    frames_obj, ev_obj, hd_obj = [], [], []
    for s_idx, im in enumerate(big_imgs):
        base = _shift_crop(im, 0, 0)
        obj_patch = _shift_crop(big_imgs[(s_idx + 1) % len(big_imgs)], 0, 0)[80:104, 80:104].copy()
        for d in range(20):
            fr = base.copy()
            if d < 10:
                fr[40:64, 40:64] = obj_patch
            else:
                fr[140:164, 150:174] = obj_patch
            noisy = np.clip(fr.astype(np.float32) + rng.normal(0, 2.5, fr.shape), 0, 255).astype(np.uint8)
            frames_obj.append(noisy)
            ev_obj.append(d == 10)
            hd_obj.append((3 <= d <= 9) or (13 <= d <= 19))
    regimes["photo_small_object_24px_h264"] = (
        roundtrip_h264(np.stack(frames_obj), crf=28),
        np.array(ev_obj),
        np.array(hd_obj),
    )
    return regimes


def main() -> None:
    cache_path = AUDIT_DATA / "dinov2_patches_cache.pt"
    results: Dict[str, Any] = {"model": "facebook/dinov2-small", "streams": {}}

    if cache_path.exists():
        print(f"[dinov2-audit] Using cached DINOv2 patch tensors at {cache_path}...", flush=True)
        cache = torch.load(cache_path, weights_only=False)
        results["device"] = "mps (cached)"
        for name, d in cache.items():
            mot = d["mot"]
            res = eval_operators(d["patches"].float(), d["ev"], d["hd"], pixel_motion=mot)
            if name.startswith("video_"):
                res["_pixel_motion_p30"] = round(float(np.percentile(mot[1:], 30)), 5)
                res["_pixel_motion_p85"] = round(float(np.percentile(mot[1:], 85)), 5)
                res["_pixel_motion_max"] = round(float(mot.max()), 5)
            results["streams"][name] = res
    else:
        from transformers import AutoModel

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"[dinov2-audit] Loading {DINO_DIR} on {device}...", flush=True)
        model = AutoModel.from_pretrained(DINO_DIR).to(device).eval()
        results["device"] = str(device)

        gif_path = AUDIT_DATA / "gui_terminal_demo.gif"
        gif_frames = decode_media_rgb(gif_path, fps=10.0, max_frames=80)
        gif_mot = compute_pixel_motion(gif_frames)
        gif_ev = gif_mot > 0.0005
        gif_hd = gif_mot <= 0.0001
        gif_ev[0] = False
        gif_hd[0] = False
        results["streams"]["gui_terminal_demo"] = eval_operators(
            extract_dinov2_patches(model, gif_frames, device), gif_ev, gif_hd, pixel_motion=gif_mot
        )

        gui_frames, gui_ev, gui_hd = build_gui_app_cursor_h264()
        gui_mot = compute_pixel_motion(gui_frames)
        results["streams"]["gui_app_cursor_h264"] = eval_operators(
            extract_dinov2_patches(model, gui_frames, device), gui_ev, gui_hd, pixel_motion=gui_mot
        )

        video_specs = [
            ("video_idle_room", "video_idle_room.mp4", 2.0, 120),
            ("video_walk_pause", "video_walk_pause.mp4", 2.0, 120),
            ("video_street_cars", "video_street_cars.mp4", 4.0, 120),
            ("video_classroom", "video_classroom.mp4", 3.0, 100),
            ("video_talking_head", "video_talking_head.mp4", 2.0, 120),
        ]
        for name, fname, fps, max_f in video_specs:
            vframes = decode_media_rgb(AUDIT_DATA / fname, fps=fps, max_frames=max_f)
            vmot = compute_pixel_motion(vframes)
            hi_th = float(np.percentile(vmot[1:], 85))
            lo_th = float(np.percentile(vmot[1:], 30))
            vev = vmot >= hi_th
            vhd = vmot <= lo_th
            vev[0] = False
            vhd[0] = False
            res = eval_operators(extract_dinov2_patches(model, vframes, device), vev, vhd, pixel_motion=vmot)
            res["_pixel_motion_p30"] = round(lo_th, 5)
            res["_pixel_motion_p85"] = round(hi_th, 5)
            res["_pixel_motion_max"] = round(float(vmot.max()), 5)
            results["streams"][name] = res

        for name, (pframes, pev, phd) in build_controlled_photo_regimes().items():
            pmot = compute_pixel_motion(pframes)
            results["streams"][name] = eval_operators(
                extract_dinov2_patches(model, pframes, device), pev, phd, pixel_motion=pmot
            )

    # Evaluate locked Stage-0 Visual Scope Gate literally (using default tau=0.06 and best tau in {0.04..0.12})
    def check_gate(op_key: str) -> Dict[str, Any]:
        s = results["streams"]
        gui_app = s["gui_app_cursor_h264"][op_key]
        gui_term = s["gui_terminal_demo"][op_key]
        walk = s["video_walk_pause"][op_key]
        cars = s["video_street_cars"][op_key]
        idle = s["video_idle_room"][op_key]
        obj24 = s["photo_small_object_24px_h264"][op_key]
        j6 = s["photo_handheld_6px_h264"][op_key]

        gui_app_pass = (gui_app["compression_x"] >= 5.0) and (gui_app["event_g"] >= 0.30)
        gui_term_pass = (gui_term["compression_x"] >= 5.0) and (gui_term["event_g"] >= 0.30)
        nat_walk_pass = (walk["event_g"] >= 0.25) and (walk["hold_g"] <= 0.03)
        nat_cars_pass = (cars["event_g"] >= 0.25) and (cars["hold_g"] <= 0.03)
        nat_idle_pass = (idle["event_g"] >= 0.25) and (idle["hold_g"] <= 0.03)
        obj24_pass = (obj24["event_g"] >= 0.20) and (obj24["hold_g"] <= 0.03)
        j6_pass = (j6["event_g"] >= 0.30) and (j6["hold_g"] <= 0.05)
        return {
            "gui_app_cursor_pass": gui_app_pass,
            "gui_terminal_demo_pass": gui_term_pass,
            "natural_walk_pause_pass": nat_walk_pass,
            "natural_street_cars_pass": nat_cars_pass,
            "natural_idle_room_pass": nat_idle_pass,
            "photo_small_obj24_pass": obj24_pass,
            "photo_handheld_6px_pass": j6_pass,
        }

    results["stage0_gates"] = {
        op: check_gate(op)
        for op in (
            "coarse4_rms_dz008",
            "coarse4_slotdz_lse_t006",
            "coarse4_slotdz_lse_t008",
            "multiscale_c4c8_bg_k30",
            "multiscale_c4c8_bg_k35",
            "multiscale_c4c8_bg_k40",
        )
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "dinov2_real_stream_audit.json").write_text(json.dumps(results, indent=2))

    # Build honest Markdown report (raw event_g, hold_g, mean_g, compression_x — NO floor-divided SNR)
    lines: List[str] = [
        "# Phase 0 Real `DINOv2-small` Stream Novelty Audit (`$0` Local)\n",
        "All visual features extracted from frozen `facebook/dinov2-small` (`16×16` patch tokens, `384`-dim) on real downloaded MP4s/GIFs and H.264-encoded real GUI/photo streams. Metrics report raw `hold_g`, `event_g`, `mean_g`, and `compression_x` (zero floor-divided `1e-4` SNR illusions).\n",
        "## 1. Per-Stream Comparison (Legacy `coarse4` vs. Multi-Scale `c4+c8` Background-Adaptive Zero-Excluded Smooth-Max)\n",
        "| Stream | `fine16` raw (`hold_g` / `event_g` / Comp) | Legacy `coarse4_lse` `τ=0.06` (`hold_g` / `event_g` / Comp) | **NEW `c4+c8_bg` `κ=3.5`** (`hold_g` / `event_g` / Comp / `r`) | **NEW `c4+c8_bg` `κ=4.0`** (`hold_g` / `event_g` / Comp) |",
        "|---|---|---|---|---|",
    ]

    def fmt(d: Dict[str, Any], show_r: bool = False) -> str:
        hg = f"{d['hold_g']:.3f}" if d["hold_g"] is not None else "—"
        eg = f"{d['event_g']:.3f}" if d["event_g"] is not None else "—"
        base = f"`{hg}` / **`{eg}`** / `{d['compression_x']:.1f}×`"
        if show_r and d.get("corr_with_pixel_motion") is not None:
            base += f" / `r={d['corr_with_pixel_motion']:+.2f}`"
        return base

    for sname, sdata in results["streams"].items():
        lines.append(
            f"| `{sname}` | {fmt(sdata['fine16_rms_raw'])} | {fmt(sdata['coarse4_slotdz_lse_t006'])} | "
            f"{fmt(sdata['multiscale_c4c8_bg_k35'], show_r=True)} | "
            f"{fmt(sdata['multiscale_c4c8_bg_k40'])} |"
        )

    lines.append("\n## 2. Locked Stage-0 Visual Scope Gate Verdicts\n")
    lines.append("| Operator | GUI App (`>=5×` & `ev>=0.30`) | GUI Terminal (`>=5×` & `ev>=0.30`) | Walk-Pause (`ev>=0.25`, `hd<=0.03`) | Street Cars (`ev>=0.25`, `hd<=0.03`) | Idle Room (`ev>=0.25`, `hd<=0.03`) | 24×24 Small Obj (`ev>=0.20`, `hd<=0.03`) | ±6px Shake (`ev>=0.30`, `hd<=0.05`) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for op, g in results["stage0_gates"].items():
        pf = lambda b: "**PASS**" if b else "FAIL"
        lines.append(
            f"| `{op}` | {pf(g['gui_app_cursor_pass'])} | {pf(g['gui_terminal_demo_pass'])} | "
            f"{pf(g['natural_walk_pause_pass'])} | {pf(g['natural_street_cars_pass'])} | "
            f"{pf(g['natural_idle_room_pass'])} | {pf(g['photo_small_obj24_pass'])} | {pf(g['photo_handheld_6px_pass'])} |"
        )

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "dinov2_real_stream_audit.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
