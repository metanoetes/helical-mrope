import os
"""Build compact (~15 MB) JPEG-packed real-media bundle for Step M0 Modal VLM diagnostics (`$0` local)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

import run_dinov2_stream_audit as aud
from helical_mrope.vlm_probes import draw_banner, encode_frames_jpeg, encode_image_jpeg

ROOT = Path(__file__).resolve().parent
AUDIT_DATA = ROOT / "audit_data"
OUT_PT = AUDIT_DATA / "m0_vlm_assets.pt"


def _pad_even(frames: np.ndarray) -> np.ndarray:
    if len(frames) % 2 == 1:
        frames = np.concatenate([frames, frames[-1:]], axis=0)
    return frames


def main() -> None:
    # Remove old 430 MB raw npz if present
    old_npz = AUDIT_DATA / "m0_vlm_eval_pack.npz"
    if old_npz.exists():
        old_npz.unlink()
        print(f"[m0-pack] Removed bloated {old_npz}", flush=True)

    print("[m0-pack] Decoding 11 real streams...", flush=True)
    gif_frames = _pad_even(aud.decode_media_rgb(AUDIT_DATA / "gui_terminal_demo.gif", fps=10.0, max_frames=80))
    gif_mot = aud.compute_pixel_motion(gif_frames)
    gif_ev, gif_hd = gif_mot > 0.0005, gif_mot <= 0.0001
    gif_ev[0] = False; gif_hd[0] = False
    stream_items: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        ("gui_terminal_demo", gif_frames, gif_ev, gif_hd, gif_mot),
    ]

    gui_frames, gui_ev, gui_hd = aud.build_gui_app_cursor_h264()
    if len(gui_frames) % 2 == 1:
        gui_frames, gui_ev, gui_hd = gui_frames[:-1], gui_ev[:-1], gui_hd[:-1]
    stream_items.append(("gui_app_cursor_h264", gui_frames, gui_ev, gui_hd, aud.compute_pixel_motion(gui_frames)))

    for name, fname, fps, max_f in [
        ("video_idle_room", "video_idle_room.mp4", 2.0, 120),
        ("video_walk_pause", "video_walk_pause.mp4", 2.0, 120),
        ("video_street_cars", "video_street_cars.mp4", 4.0, 120),
        ("video_classroom", "video_classroom.mp4", 3.0, 100),
        ("video_talking_head", "video_talking_head.mp4", 2.0, 120),
    ]:
        vf = _pad_even(aud.decode_media_rgb(AUDIT_DATA / fname, fps=fps, max_frames=max_f))
        vm = aud.compute_pixel_motion(vf)
        vev = vm >= float(np.percentile(vm[1:], 85))
        vhd = vm <= float(np.percentile(vm[1:], 30))
        vev[0] = False; vhd[0] = False
        stream_items.append((name, vf, vev, vhd, vm))

    for name, (pf, pev, phd) in aud.build_controlled_photo_regimes().items():
        if len(pf) % 2 == 1:
            pf, pev, phd = pf[:-1], pev[:-1], phd[:-1]
        stream_items.append((name, pf, pev, phd, aud.compute_pixel_motion(pf)))

    streams_out: Dict[str, Any] = {}
    for name, frames, ev, hd, mot in stream_items:
        streams_out[name] = {
            "jpegs": encode_frames_jpeg(frames, quality=92),
            "ev": ev.astype(np.bool_),
            "hd": hd.astype(np.bool_),
            "mot": mot.astype(np.float32),
        }

    # Strictly disjoint calibration vs. eval metadata referencing slices of real streams
    cal_videos = [
        {"source": "video_street_cars", "s0": 0, "s1": 40,
         "prompt": "Describe the traffic and vehicles moving down the street in this clip.",
         "target": "Vehicles drive along a city street with intermittent pauses in motion across frames."},
        {"source": "video_walk_pause", "s0": 0, "s1": 40,
         "prompt": "Describe the person's movement pattern in this video.",
         "target": "A person walks across the scene and pauses periodically while the camera observes."},
        {"source": "video_classroom", "s0": 0, "s1": 40,
         "prompt": "Describe what is happening in the classroom video.",
         "target": "People sit and move subtly inside a classroom setting with steady lighting."},
        {"source": "photo_smooth_pan_3px_h264", "s0": 0, "s1": 40,
         "prompt": "Describe the camera motion in this video.",
         "target": "The camera pans smoothly across static photographs separated by sharp scene transitions."},
        {"source": "gui_app_cursor_h264", "s0": 0, "s1": 40,
         "prompt": "Describe the software interface shown in these screen frames.",
         "target": "An application interface stays steady between discrete screen transitions with a blinking cursor."},
    ]

    eval_videos = [
        {"source": "video_idle_room", "s0": 0, "s1": 48,
         "prompt": "Describe what happens in this room over the duration of the clip.",
         "target": "The room remains mostly still for extended intervals punctuated by bursts of visible movement."},
        {"source": "video_talking_head", "s0": 0, "s1": 48,
         "prompt": "Describe the subject shown in this video clip.",
         "target": "A speaker appears on camera making facial expressions and subtle head movements over time."},
        {"source": "gui_terminal_demo", "s0": 0, "s1": 48,
         "prompt": "Describe the activity shown in this terminal recording.",
         "target": "A command-line terminal screen remains idle between brief bursts of typed commands and output."},
        {"source": "photo_static_tripod_h264", "s0": 0, "s1": 48,
         "prompt": "Describe how the images change over time in this sequence.",
         "target": "Static photographs remain fixed on screen for long holds before cutting cleanly to new scenes."},
        {"source": "photo_handheld_6px_h264", "s0": 0, "s1": 48,
         "prompt": "Describe the visual stability and transitions in this clip.",
         "target": "Each scene exhibits minor handheld camera jitter during holds followed by abrupt cuts to new scenes."},
        {"source": "gui_app_cursor_h264", "s0": 60, "s1": 108,
         "prompt": "Describe the interface behavior shown in this recording.",
         "target": "Multiple application views hold steady with minor cursor blinking between discrete screen updates."},
    ]

    # Disjoint single-image spatial & OCR evals
    gui_paths = sorted(aud.GUI_DIR.glob("pinyin-chat-*.png"))
    photo_paths_all = sorted(aud.PHOTO_DIR.glob("*.jpg"))
    photo_paths_eval = photo_paths_all[6:12] if len(photo_paths_all) >= 12 else photo_paths_all[:6]

    eval_images: List[Dict[str, Any]] = []
    for gp in gui_paths[:6]:
        im = aud.load_rgb_image(gp, size=224)
        eval_images.append({
            "kind": "gui_screenshot",
            "jpeg": encode_image_jpeg(im, quality=95),
            "prompt": "Describe the user interface layout, panels, and visible text elements in this screenshot.",
            "target": "This is a desktop chat and language learning application interface containing structured panels, buttons, and readable text fields.",
        })

    rng = np.random.default_rng(2026)
    for pi, pp in enumerate(photo_paths_eval[:6]):
        im = aud.load_rgb_image(pp, size=224)
        code = f"{int(rng.integers(1000, 9999))}"
        tag = ["NORTH", "SOUTH", "EAST", "WEST", "CENTER", "CORNER"][pi % 6]
        im_ocr = draw_banner(im, f"TAG:{tag} ID:{code}", (12, 16 + 24 * (pi % 4), 212, 56 + 24 * (pi % 4)), font_size=18)
        eval_images.append({
            "kind": "photo_ocr",
            "jpeg": encode_image_jpeg(im_ocr, quality=95),
            "prompt": "Read the exact 4-digit ID displayed in the banner on this image. Reply with only the 4 digits.",
            "target": code,
            "answer": code,
        })

    # 6 base 256x256 photos for deterministic probe synthesis on Modal
    base_photos_256 = [encode_image_jpeg(aud.load_rgb_image(p, size=256), quality=95) for p in photo_paths_all[:6]]

    # Local prose passages for pure-text Step-0 NLL sanity check (zero external downloads needed!)
    paper_txt = Path(os.environ.get("SGR_PAPER_PATH", str(ROOT.parent / "state-gated-rope/PAPER.md"))).read_text(errors="ignore")
    # Split into disjoint 4,500-char chunks (cal chunk 0 vs eval chunks 2..9)
    cal_text = paper_txt[:4500]
    eval_texts = [paper_txt[9000 + i * 4500 : 9000 + (i + 1) * 4500] for i in range(8) if 9000 + (i + 1) * 4500 <= len(paper_txt)]

    bundle = {
        "streams": streams_out,
        "cal_videos": cal_videos,
        "eval_videos": eval_videos,
        "eval_images": eval_images,
        "base_photos_256": base_photos_256,
        "cal_text": cal_text,
        "eval_texts": eval_texts,
    }
    torch.save(bundle, OUT_PT)
    size_mb = OUT_PT.stat().st_size / (1024 * 1024)
    print(f"[m0-pack] Wrote compact {OUT_PT} ({size_mb:.2f} MB) | {len(streams_out)} streams, {len(eval_images)} imgs, {len(eval_texts)} text chunks", flush=True)


if __name__ == "__main__":
    main()
