"""Deterministic compact JPEG asset serialization & streaming VLM capability probes.

Allows Step M0/M1 Modal runs to upload a single ~15 MB lossless/HQ-JPEG bundle of real media
and deterministically construct the exact streaming VLM probes on GPU with zero ffmpeg/network I/O.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def encode_frames_jpeg(frames_u8: np.ndarray, quality: int = 92) -> List[bytes]:
    out: List[bytes] = []
    for f in range(frames_u8.shape[0]):
        buf = io.BytesIO()
        Image.fromarray(frames_u8[f]).save(buf, format="JPEG", quality=quality)
        out.append(buf.getvalue())
    return out


def decode_frames_jpeg(jpeg_list: Sequence[bytes]) -> np.ndarray:
    arrs = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8) for b in jpeg_list]
    return np.stack(arrs, axis=0)


def encode_image_jpeg(img_u8: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def decode_image_jpeg(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def shift_crop(img_big: np.ndarray, dx: int, dy: int, size: int = 224) -> np.ndarray:
    H, W, _ = img_big.shape
    cx = max(0, min(W - size, (W - size) // 2 + dx))
    cy = max(0, min(H - size, (H - size) // 2 + dy))
    return img_big[cy : cy + size, cx : cx + size].copy()


def draw_banner(
    img_u8: np.ndarray,
    text: str,
    box: Tuple[int, int, int, int],
    bg: Tuple[int, int, int] = (15, 15, 20),
    fg: Tuple[int, int, int] = (255, 255, 255),
    font_size: int = 22,
) -> np.ndarray:
    pil = Image.fromarray(img_u8.copy())
    draw = ImageDraw.Draw(pil)
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=bg, outline=(235, 235, 235), width=2)
    draw.text((x0 + 8, y0 + 8), text, fill=fg, font=_load_font(font_size))
    return np.asarray(pil, dtype=np.uint8)


def draw_dashboard(
    base_u8: np.ndarray,
    kvs: Dict[str, str],
    highlight_key: str | None = None,
    small_badge: Tuple[str, Tuple[int, int, int]] | None = None,
    cursor_on: bool = False,
) -> np.ndarray:
    pil = Image.fromarray(base_u8.copy())
    draw = ImageDraw.Draw(pil)
    f_lbl = _load_font(13)
    f_val = _load_font(20)
    coords = {
        "ALPHA": (8, 10, 108, 64),
        "BETA":  (116, 10, 216, 64),
        "GAMMA": (8, 72, 108, 126),
        "DELTA": (116, 72, 216, 126),
    }
    for k, box in coords.items():
        if k not in kvs:
            continue
        bg = (20, 55, 120) if k == highlight_key else (20, 24, 32)
        outline = (255, 220, 60) if k == highlight_key else (200, 205, 215)
        draw.rectangle(list(box), fill=bg, outline=outline, width=2)
        draw.text((box[0] + 6, box[1] + 4), k, fill=(180, 220, 255), font=f_lbl)
        draw.text((box[0] + 6, box[1] + 24), str(kvs[k]), fill=(255, 255, 255), font=f_val)

    if small_badge is not None:
        txt, col = small_badge
        draw.rectangle([176, 176, 216, 212], fill=col, outline=(255, 255, 255), width=2)
        draw.text((188, 182), txt, fill=(255, 255, 255), font=_load_font(20))

    if cursor_on:
        draw.rectangle([16, 194, 20, 210], fill=(255, 255, 255))

    return np.asarray(pil, dtype=np.uint8)


def generate_streaming_probes(
    base_photos_256: Sequence[np.ndarray],
    horizons_pk: Sequence[int] = (16, 64, 128, 256, 512),
    horizons_ov: Sequence[int] = (32, 96, 160),
    n_trials_pk: int = 4,
    n_trials_ov: int = 4,
    n_trials_sm: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministically generate all 4 streaming VLM capability probes from real base photos."""
    probes: Dict[str, List[Dict[str, Any]]] = {
        "passkey_dwell": [],
        "kv_overwrite": [],
        "kv_overwrite_u8": [],
        "small_edit_bg": [],
    }
    n_ph = len(base_photos_256)

    # 1. Visual Passkey + Idle Dwell (`16, 64, 128, 256` frames)
    rng_p = np.random.default_rng(314)
    for horizon in horizons_pk:
        for trial in range(n_trials_pk):
            code = f"{int(rng_p.integers(1000, 9999))}"
            im_a = shift_crop(base_photos_256[trial % n_ph], 0, 0, size=224)
            im_b = base_photos_256[(trial + 1) % n_ph]
            card_a = draw_banner(im_a, f"PASSKEY: {code}", (14, 84, 210, 136), bg=(15, 25, 65), font_size=20)
            frames = [card_a.copy(), card_a.copy()]
            for _ in range(2, horizon):
                dx = int(rng_p.integers(-4, 5))
                dy = int(rng_p.integers(-4, 5))
                crop = shift_crop(im_b, dx, dy, size=224)
                noisy = np.clip(crop.astype(np.float32) + rng_p.normal(0, 2.5, crop.shape), 0, 255).astype(np.uint8)
                frames.append(noisy)
            probes["passkey_dwell"].append({
                "horizon": int(horizon),
                "trial": int(trial),
                "code": code,
                "frames": np.stack(frames, axis=0),
                "prompt": "In the first frame of this video, a blue banner displays a 4-digit PASSKEY. What is the exact 4-digit PASSKEY? Reply with only the 4 digits.",
            })

    # 2. Visual KV-Overwrite Stream (`32, 96, 160` frames: 2 overwritten 3x + 2 untouched from frame 0)
    rng_ov = np.random.default_rng(2718)
    for horizon in horizons_ov:
        for trial in range(n_trials_ov):
            base_im = shift_crop(base_photos_256[(trial + 2) % n_ph], 0, 0, size=224)
            vals = [f"{int(rng_ov.integers(10, 99))}" for _ in range(10)]
            while len(set(vals)) < 10:
                vals = [f"{int(rng_ov.integers(10, 99))}" for _ in range(10)]
            a0, a1, a2, a3 = vals[0], vals[1], vals[2], vals[3]
            b0, b1, b2, b3 = vals[4], vals[5], vals[6], vals[7]
            g0, d0 = vals[8], vals[9]

            seg = (horizon // 4)
            seg -= seg % 2
            rem = horizon - 3 * seg
            epochs = [
                (seg, {"ALPHA": a0, "BETA": b0, "GAMMA": g0, "DELTA": d0}, None),
                (seg, {"ALPHA": a1, "BETA": b1}, "ALPHA"),
                (seg, {"ALPHA": a2, "BETA": b2}, "BETA"),
                (rem, {"ALPHA": a3, "BETA": b3}, "ALPHA"),
            ]
            frames = []
            for seg_len, kv_dict, hl in epochs:
                for d in range(seg_len):
                    fr = draw_dashboard(base_im, kv_dict, highlight_key=hl, cursor_on=(d % 2 == 1))
                    noisy = np.clip(fr.astype(np.float32) + rng_ov.normal(0, 1.5, fr.shape), 0, 255).astype(np.uint8)
                    frames.append(noisy)
            probes["kv_overwrite"].append({
                "horizon": int(horizon),
                "trial": int(trial),
                "overwritten_latest": a3,
                "overwritten_stale": [a0, a1, a2],
                "untouched_val": g0,
                "frames": np.stack(frames[:horizon], axis=0),
                "prompt_over": "The status card ALPHA was updated multiple times during this video. What is the FINAL (most recent) 2-digit number shown for ALPHA? Reply with only the 2 digits.",
                "prompt_untouched": "The status card GAMMA appeared at the beginning of this video. What was the 2-digit number shown for GAMMA? Reply with only the 2 digits.",
            })

    # 2B. High-Overwrite Visual State Tracking (`U = 8` updates over `F = 160` frames!)
    rng_u8 = np.random.default_rng(8888)
    for trial in range(n_trials_ov):
        base_im = shift_crop(base_photos_256[(trial + 1) % n_ph], 0, 0, size=224)
        vals_u8 = list(rng_u8.choice(np.arange(10, 100), size=18, replace=False))
        a_seq = [str(int(v)) for v in vals_u8[:8]]
        b_seq = [str(int(v)) for v in vals_u8[8:16]]
        g0, d0 = str(int(vals_u8[16])), str(int(vals_u8[17]))
        frames_u8 = []
        seg = 20  # 8 epochs * 20 frames = 160 frames
        for ep in range(8):
            kv_dict = {"ALPHA": a_seq[ep], "BETA": b_seq[ep]}
            if ep == 0:
                kv_dict["GAMMA"] = g0
                kv_dict["DELTA"] = d0
            hl = "ALPHA" if (ep % 2 == 1) else ("BETA" if ep > 0 else None)
            for d in range(seg):
                fr = draw_dashboard(base_im, kv_dict, highlight_key=hl, cursor_on=(d % 2 == 1))
                noisy = np.clip(fr.astype(np.float32) + rng_u8.normal(0, 1.5, fr.shape), 0, 255).astype(np.uint8)
                frames_u8.append(noisy)
        probes["kv_overwrite_u8"].append({
            "horizon": 160,
            "updates": 8,
            "trial": int(trial),
            "overwritten_latest": a_seq[-1],
            "overwritten_stale": a_seq[:-1],
            "untouched_val": g0,
            "frames": np.stack(frames_u8, axis=0),
            "prompt_over": "The status card ALPHA was updated 8 times during this video. What is the FINAL (most recent) 2-digit number shown for ALPHA? Reply with only the 2 digits.",
            "prompt_untouched": "The status card GAMMA appeared only at the beginning of this video. What was the 2-digit number shown for GAMMA? Reply with only the 2 digits.",
        })

    # 3. Small Localized Edit on Static Dashboard (Anti-Frame-Drop Wedge: 3 transient + 3 persistent)
    rng_sm = np.random.default_rng(1618)
    for trial in range(n_trials_sm):
        base_im = shift_crop(base_photos_256[trial % n_ph], 0, 0, size=224)
        init_digit = str(int(rng_sm.integers(1, 5)))
        edit_digit = str(int(rng_sm.integers(5, 10)))
        init_kvs = {
            "ALPHA": f"{int(rng_sm.integers(10, 99))}",
            "BETA":  f"{int(rng_sm.integers(10, 99))}",
            "GAMMA": f"{int(rng_sm.integers(10, 99))}",
            "DELTA": f"{int(rng_sm.integers(10, 99))}",
        }
        edit_start = 28 + 2 * (trial % 4)
        frames = []
        for f in range(64):
            is_edit = (edit_start <= f < edit_start + 4) if trial < 3 else (f >= edit_start)
            badge = (edit_digit, (180, 30, 30)) if is_edit else (init_digit, (35, 110, 50))
            fr = draw_dashboard(base_im, init_kvs, small_badge=badge, cursor_on=(f % 2 == 1))
            noisy = np.clip(fr.astype(np.float32) + rng_sm.normal(0, 2.0, fr.shape), 0, 255).astype(np.uint8)
            frames.append(noisy)
        probes["small_edit_bg"].append({
            "trial": int(trial),
            "mode": "transient" if trial < 3 else "persistent",
            "init_digit": init_digit,
            "edit_digit": edit_digit,
            "edit_start": int(edit_start),
            "frames": np.stack(frames, axis=0),
            "prompt": (
                "Watch the small square badge in the bottom-right corner of the screen. "
                "It starts green with one digit, then turns red with a new digit later in the video. "
                "What single digit appears inside the red badge? Reply with only the single digit."
            ),
        })

    return probes
