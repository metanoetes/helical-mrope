"""Build held-out VoiceBank-DEMAND Mimi RVQ-0 evaluation bundle ($0 local, fp32 kyutai/mimi).

Encodes 120 real held-out VoiceBank-DEMAND testset utterances into 5 matched multi-utterance streams:
  - clean_1.0x     (normal speed + 0.5s clean pauses)
  - clean_0.5x     (0.5x slow speech via ffmpeg atempo=0.5 + 0.5s clean pauses)
  - clean_1.5x     (1.5x fast speech via ffmpeg atempo=1.5 + 0.5s clean pauses)
  - clean_pause2s  (normal speed + 2.0s clean pauses)
  - noisy_pause2s  (real noisy_testset_wav + 2.0s matched ambient-noise pauses)

Saves compact `audit_data/voicebank_mimi_eval.npz` containing uint16 token arrays and exact uint8
`speech_mask` (1 = spoken utterance frames, 0 = inserted pause frames) + utterance boundary lengths.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import MimiModel

FFMPEG = "/opt/homebrew/bin/ffmpeg"
CLEAN_DIR = Path("/Users/peterwei/wokshop/reciprocator/data/voicebank/clean_testset_wav")
NOISY_DIR = Path("/Users/peterwei/wokshop/reciprocator/data/voicebank/noisy_testset_wav")
OUT_NPZ = Path("/Users/peterwei/wokshop/helical-mrope/audit_data/voicebank_mimi_eval.npz")
OUT_META = Path("/Users/peterwei/wokshop/helical-mrope/audit_data/voicebank_mimi_eval_meta.json")
SR = 24000
FRAME_SAMPLES = 1920  # 24000 / 12.5 = 1920 samples per Mimi frame


def load_wav_24k(path: Path, atempo: float = 1.0) -> np.ndarray:
    cmd = [FFMPEG, "-v", "error", "-i", str(path)]
    if abs(atempo - 1.0) > 1e-3:
        cmd += ["-filter:a", f"atempo={atempo:.3f}"]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).copy()


@torch.no_grad()
def encode_stream_in_chunks(
    mimi: MimiModel,
    segments: List[Tuple[np.ndarray, int]],
    device: torch.device,
    utts_per_chunk: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode list of `(wav_chunk, is_speech)` grouped into ~40-60s streams for clean Mimi context.

    Returns `(tokens_u16, speech_mask_u8)` of identical length.
    """
    all_toks: List[np.ndarray] = []
    all_mask: List[np.ndarray] = []

    # Group pairs of (speech, pause) into chunks of `utts_per_chunk` utterances (~40-80s)
    pair_stride = utts_per_chunk * 2
    for start in range(0, len(segments), pair_stride):
        sub = segments[start : start + pair_stride]
        wav_parts: List[np.ndarray] = []
        sample_mask_parts: List[np.ndarray] = []
        for w, is_sp in sub:
            wav_parts.append(w)
            sample_mask_parts.append(np.full(len(w), is_sp, dtype=np.uint8))
        wav_cat = np.concatenate(wav_parts)
        mask_cat = np.concatenate(sample_mask_parts)

        x = torch.from_numpy(wav_cat).to(device=device, dtype=torch.float32)[None, None, :]
        codes = mimi.encode(x, num_quantizers=1).audio_codes[0, 0].cpu().numpy().astype(np.uint16)
        n_frames = len(codes)

        # Map each 1920-sample Mimi frame to speech (1) if >=50% of its samples come from speech
        f_mask = np.zeros(n_frames, dtype=np.uint8)
        for fi in range(n_frames):
            s0 = fi * FRAME_SAMPLES
            s1 = min(len(mask_cat), s0 + FRAME_SAMPLES)
            if s1 > s0 and mask_cat[s0:s1].mean() >= 0.5:
                f_mask[fi] = 1
        all_toks.append(codes)
        all_mask.append(f_mask)

    return np.concatenate(all_toks), np.concatenate(all_mask)


def main() -> None:
    t0 = time.time()
    # Mimi fp32 matches anilkeshwani/mls-mimi-srvq_0 (99.958% exact match); run on CPU/MPS fp32
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[vb-mimi] Loading kyutai/mimi (fp32) on {device}...", flush=True)
    mimi = MimiModel.from_pretrained("kyutai/mimi").to(device=device, dtype=torch.float32).eval()

    clean_files = sorted(CLEAN_DIR.glob("*.wav"))[:120]
    assert len(clean_files) == 120, f"Expected >=120 VoiceBank wavs, found {len(clean_files)}"

    p05 = np.zeros(int(0.5 * SR), dtype=np.float32)
    p20 = np.zeros(int(2.0 * SR), dtype=np.float32)

    cond_segments: Dict[str, List[Tuple[np.ndarray, int]]] = {
        "clean_1.0x": [],
        "clean_0.5x": [],
        "clean_1.5x": [],
        "clean_pause2s": [],
        "noisy_pause2s": [],
    }
    print("[vb-mimi] Decoding 120 VoiceBank testset utterances across 5 conditions...", flush=True)
    for f in clean_files:
        w10 = load_wav_24k(f, atempo=1.0)
        w05 = load_wav_24k(f, atempo=0.5)
        w15 = load_wav_24k(f, atempo=1.5)
        wn = load_wav_24k(NOISY_DIR / f.name, atempo=1.0)
        # Synthesize 2.0s real ambient-noise pause from the utterance's own trailing ambient floor
        tail = wn[-min(int(0.15 * SR), len(wn)) :]
        if len(tail) < 16:
            tail = np.zeros(2400, dtype=np.float32)
        reps_needed = int(2.0 * SR) // len(tail) + 2
        # Alternate forward/reversed tail to avoid periodic click artifacts
        tile_pair = np.concatenate([tail, tail[::-1]])
        noisy_p20 = np.tile(tile_pair, reps_needed // 2 + 1)[: int(2.0 * SR)].astype(np.float32)

        cond_segments["clean_1.0x"].extend([(w10, 1), (p05, 0)])
        cond_segments["clean_0.5x"].extend([(w05, 1), (p05, 0)])
        cond_segments["clean_1.5x"].extend([(w15, 1), (p05, 0)])
        cond_segments["clean_pause2s"].extend([(w10, 1), (p20, 0)])
        cond_segments["noisy_pause2s"].extend([(wn, 1), (noisy_p20, 0)])

    arrays: Dict[str, np.ndarray] = {}
    meta: Dict[str, Dict[str, float]] = {}
    for name, segs in cond_segments.items():
        toks, smask = encode_stream_in_chunks(mimi, segs, device=device, utts_per_chunk=12)
        arrays[f"{name}_tokens"] = toks
        arrays[f"{name}_speech_mask"] = smask
        rep_all = float((toks[1:] == toks[:-1]).mean())
        sp_idx = smask == 1
        meta[name] = {
            "n_tokens": int(len(toks)),
            "n_speech_tokens": int(sp_idx.sum()),
            "speech_frac": round(float(sp_idx.mean()), 4),
            "repeat_rate": round(rep_all, 4),
            "min_tok": int(toks.min()),
            "max_tok": int(toks.max()),
        }
        print(f"  [{name}] {meta[name]}", flush=True)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **arrays)
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(f"[vb-mimi] Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1024:.1f} KB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
