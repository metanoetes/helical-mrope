"""Fetch small open-source video/screencast clips and cache facebook/dinov2-small locally."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from transformers import AutoModel

OUT = Path("/Users/peterwei/wokshop/helical-mrope/audit_data")
OUT.mkdir(parents=True, exist_ok=True)

CLIPS = {
    "video_idle_room.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/one-by-one-person-detection.mp4",
    "video_classroom.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/classroom.mp4",
    "video_walk_pause.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/face-demographics-walking-and-pause.mp4",
    "video_street_cars.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4",
    "video_talking_head.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/head-pose-face-detection-male.mp4",
    "gui_terminal_demo.gif": "https://github.com/charmbracelet/vhs/raw/main/examples/demo.gif",
    "gui_neovim_demo.gif": "https://github.com/charmbracelet/vhs/raw/main/examples/neovim/neovim.gif",
}


def main() -> None:
    for fname, url in CLIPS.items():
        dest = OUT / fname
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[skip] {fname} ({dest.stat().st_size // 1024} KB)")
            continue
        try:
            print(f"[get]  {fname} <- {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "helical-mrope-audit/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f"[ok]   {fname} ({len(data) // 1024} KB)", flush=True)
        except Exception as e:
            print(f"[warn] {fname} failed: {e}", flush=True)

    dino_dir = OUT / "dinov2_small"
    if not (dino_dir / "config.json").exists():
        print("[get]  facebook/dinov2-small -> audit_data/dinov2_small", flush=True)
        model = AutoModel.from_pretrained("facebook/dinov2-small")
        model.save_pretrained(dino_dir)
        print("[ok]   saved facebook/dinov2-small", flush=True)
    else:
        print("[skip] dinov2_small already cached", flush=True)


if __name__ == "__main__":
    main()
