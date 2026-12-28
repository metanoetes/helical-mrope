import os
"""Zero-shot real-stream novelty & camera-jitter audit ($0, 100% local/sandboxed).

Measures causal EMA cosine-novelty profiles, clock compression ratios, event-boundary
spike SNR, speaking-rate invariance, and camera-jitter fragility across real local data:
  1. BPE Text baseline (real technical prose via tiktoken GPT-2 BPE + Paper 1 trained ref)
  2. Real Human Speech — Clean vs. Noisy (VoiceBank-DEMAND testset, 50 Hz log-Mel frames)
     including real 0.5x / 1.0x / 1.5x speaking-rate invariance via ffmpeg atempo
  3. Real Music Audio (50 Hz log-Mel frames from local MP3 tracks)
  4. Real GUI App Trajectory (6 real UI screenshots with idle holds, blinking cursor,
     modal/view transitions, and H.264 crf=28 compression)
  5. Real Photographic Video Camera-Jitter & Pan Suite (real high-res images passed through
     real H.264 crf=28 encoding with sensor noise, +-2px / +-6px handheld shake, slow pan,
     and exposure flicker, comparing Slot-EMA vs Coarse-Slot-EMA vs Global-EMA vs Dead-Zone)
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
VOICEBANK_CLEAN = Path(os.environ.get("VOICEBANK_CLEAN_DIR", "./data/voicebank/clean_testset_wav"))
VOICEBANK_NOISY = Path(os.environ.get("VOICEBANK_NOISY_DIR", "./data/voicebank/noisy_testset_wav"))
MUSIC_DIR = Path(os.environ.get("AUDIT_MUSIC_DIR", "./audit_data/music"))
GUI_DIR = Path(os.environ.get("AUDIT_GUI_DIR", "./audit_data/gui"))
PHOTO_DIR = Path(os.environ.get("AUDIT_PHOTO_DIR", "./audit_data/photos"))
TEXT_PATH = Path(os.environ.get("AUDIT_TEXT_PATH", str(Path(__file__).resolve().parent / "README.md")))


# ---------------------------------------------------------------------------
# Core causal EMA cosine-novelty operators (matching Helical State-Gated RoPE)
# ---------------------------------------------------------------------------

def causal_ema_novelty_1d(u: torch.Tensor, gamma: float = 0.65) -> torch.Tensor:
    """1D causal EMA cosine novelty nu_t in [0, 2] for u: (T, D)."""
    u = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
    T, D = u.shape
    s = torch.zeros(D, dtype=torch.float32)
    nus = torch.empty(T, dtype=torch.float32)
    for t in range(T):
        if t == 0:
            nus[t] = 1.0
        else:
            s_norm = math.sqrt(float((s * s).sum()) + 1e-6)
            cos = float((u[t] * s).sum()) / s_norm
            nus[t] = max(0.0, min(2.0, 1.0 - cos))
        s = gamma * s + (1.0 - gamma) * u[t]
    return nus


def causal_slot_ema_novelty(
    patches: torch.Tensor,
    gamma: float = 0.65,
    pool: str = "rms",
) -> torch.Tensor:
    """Frame-level slot-EMA novelty nu_f for patches: (F, P, D)."""
    u = F.normalize(patches.float(), p=2.0, dim=-1, eps=1e-8)
    F_len, P, D = u.shape
    s = torch.zeros(P, D, dtype=torch.float32)
    nu_frame = torch.empty(F_len, dtype=torch.float32)
    for f in range(F_len):
        if f == 0:
            nu_frame[f] = 1.0
        else:
            s_norm = torch.sqrt((s * s).sum(dim=-1) + 1e-6)
            cos = (u[f] * s).sum(dim=-1) / s_norm
            nu_slot = (1.0 - cos).clamp(min=0.0, max=2.0)
            if pool == "rms":
                nu_frame[f] = torch.sqrt(nu_slot.pow(2).mean() + 1e-8)
            elif pool == "mean":
                nu_frame[f] = nu_slot.mean()
            elif pool == "p90":
                nu_frame[f] = torch.quantile(nu_slot, 0.90)
        s = gamma * s + (1.0 - gamma) * u[f]
    return nu_frame


def ticks_from_nu(nu: torch.Tensor, kappa: float = 2.0, deadzone: float = 0.0) -> torch.Tensor:
    eff = (nu - deadzone).clamp(min=0.0)
    return torch.tanh(kappa * eff)


def summarize_clock(
    nu: torch.Tensor,
    event_mask: np.ndarray | None = None,
    hold_mask: np.ndarray | None = None,
    kappa: float = 2.0,
    deadzone: float = 0.0,
) -> Dict[str, float]:
    g = ticks_from_nu(nu, kappa=kappa, deadzone=deadzone).numpy()
    nu_np = nu.numpy()
    # Skip frame 0 (cold-start EMA initialization)
    nu_s = nu_np[1:]
    g_s = g[1:]
    out: Dict[str, float] = {
        "mean_nu": round(float(nu_s.mean()), 4),
        "p10_nu": round(float(np.percentile(nu_s, 10)), 4),
        "p50_nu": round(float(np.percentile(nu_s, 50)), 4),
        "p90_nu": round(float(np.percentile(nu_s, 90)), 4),
        "mean_g": round(float(g_s.mean()), 4),
        "compression_x": round(1.0 / max(float(g_s.mean()), 1e-4), 2),
        "frac_quiet_nu_lt_005": round(float((nu_s < 0.05).mean()), 3),
        "frac_quiet_nu_lt_015": round(float((nu_s < 0.15).mean()), 3),
    }
    if event_mask is not None and hold_mask is not None:
        ev_nu = float(nu_np[event_mask].mean()) if event_mask.any() else 0.0
        hd_nu = float(nu_np[hold_mask].mean()) if hold_mask.any() else 0.0
        ev_g = float(g[event_mask].mean()) if event_mask.any() else 0.0
        hd_g = float(g[hold_mask].mean()) if hold_mask.any() else 0.0
        out["event_nu"] = round(ev_nu, 4)
        out["hold_nu"] = round(hd_nu, 4)
        out["event_g"] = round(ev_g, 4)
        out["hold_g"] = round(hd_g, 4)
        out["spike_snr_g"] = round(ev_g / max(hd_g, 1e-4), 2)
    return out


# ---------------------------------------------------------------------------
# Audio helpers (pure ffmpeg + PyTorch log-Mel 50 Hz frames, matching Whisper/Mimi)
# ---------------------------------------------------------------------------

def load_audio_pcm16k(path: Path, atempo: float = 1.0, max_sec: float | None = None) -> np.ndarray:
    cmd = [FFMPEG, "-v", "error", "-i", str(path)]
    if max_sec is not None:
        cmd += ["-t", str(max_sec)]
    if abs(atempo - 1.0) > 1e-3:
        cmd += ["-filter:a", f"atempo={atempo:.3f}"]
    cmd += ["-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).copy()


def log_mel_50hz(wav: np.ndarray, sr: int = 16000, n_mels: int = 64) -> Tuple[torch.Tensor, np.ndarray]:
    """Compute 50 Hz (20 ms hop, 25 ms win) centered log-Mel frames + frame RMS energy."""
    x = torch.from_numpy(wav).float()
    n_fft = 512
    hop = 320   # 20 ms -> 50 Hz (exact HuBERT / Whisper-stride2 / audio-LM frame rate)
    win = 400   # 25 ms
    window = torch.hann_window(win)
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True)
    power = spec.abs().pow(2)  # (n_fft//2 + 1, T)

    # Mel filterbank (triangular, 80..7600 Hz)
    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0, sr / 2, n_freqs)
    mel_lo = 2595.0 * math.log10(1.0 + 80.0 / 700.0)
    mel_hi = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
    mels = torch.linspace(mel_lo, mel_hi, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    fb = torch.zeros(n_mels, n_freqs)
    for m in range(n_mels):
        f_l, f_c, f_r = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - f_l) / max(float(f_c - f_l), 1e-6)
        dn = (f_r - freqs) / max(float(f_r - f_c), 1e-6)
        fb[m] = torch.clamp(torch.minimum(up, dn), min=0.0)

    mel_e = torch.matmul(fb, power).clamp(min=1e-10)
    log_mel = torch.log(mel_e).transpose(0, 1)  # (T, n_mels)
    # Remove per-stream DC mean across time so cosine similarity captures spectral shape,
    # not a shared constant negative offset (-15 dB) that inflates cosine to 0.999!
    log_mel_centered = log_mel - log_mel.mean(dim=0, keepdim=True)
    # Energy per frame in dB for silence vs speech onset detection
    frame_db = (10.0 * torch.log10(power.mean(dim=0).clamp(min=1e-10))).numpy()
    return log_mel_centered, frame_db


# ---------------------------------------------------------------------------
# Image / Video helpers (pure ffmpeg decoding + realistic H.264 re-encoding)
# ---------------------------------------------------------------------------

def load_rgb_image(path: Path, size: int = 224) -> np.ndarray:
    """Decode any PNG/JPG to uint8 (size, size, 3) via ffmpeg."""
    cmd = [
        FFMPEG, "-v", "error", "-i", str(path),
        "-vf", f"scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.uint8).reshape(size, size, 3).copy()


def roundtrip_h264(frames_u8: np.ndarray, crf: int = 28, fps: int = 4) -> np.ndarray:
    """Pass (F, H, W, 3) uint8 video through real H.264 libx264 compression and decode back."""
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


def extract_patch_features(
    frames_u8: np.ndarray,
    grid: int = 16,
    coarse_blur: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract patch-grid embeddings (F, grid*grid, D) and global frame embedding (F, D_glob).

    Uses normalized RGB + spatial Sobel edge gradients (5 channels/pixel) pooled into
    `grid x grid` patches (like ViT patchification + lightweight conv stem) with per-clip
    channel centering so cosine similarity measures genuine visual structure (not gray DC bias).
    """
    x = torch.from_numpy(frames_u8).float().permute(0, 3, 1, 2) / 255.0  # (F, 3, H, W)
    if coarse_blur > 1:
        k = coarse_blur
        x = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
    # Grayscale spatial gradients (Sobel-like finite differences)
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    feat = torch.cat([x - 0.5, 2.0 * gx, 2.0 * gy], dim=1)  # (F, 5, H, W)

    F_len, C, H, W = feat.shape
    ph, pw = H // grid, W // grid
    # Downsample each patch to a 4x4 subgrid -> 5 * 16 = 80-dim patch descriptor
    sub = F.adaptive_avg_pool2d(feat, (grid * 4, grid * 4))  # (F, 5, grid*4, grid*4)
    patches = (
        sub.view(F_len, C, grid, 4, grid, 4)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(F_len, grid * grid, C * 16)
    )
    # Global frame embedding: 4x4 spatial pyramid + color/gradient mean/std (translation-tolerant!)
    g_pyr = F.adaptive_avg_pool2d(feat, (4, 4)).reshape(F_len, -1)  # (F, 80)
    # Also compute a shift-invariant histogram/moments global descriptor (mean + std across space)
    g_inv = torch.cat([feat.mean(dim=(2, 3)), feat.std(dim=(2, 3))], dim=-1)  # (F, 10)
    # Also compute coarser 4x4 grid patches (64 px receptive field -> tolerates +-6px shake!)
    return patches, torch.cat([g_pyr, g_inv], dim=-1)


def extract_coarse_slot_patches(frames_u8: np.ndarray, grid: int = 4) -> torch.Tensor:
    """Coarse 4x4 spatial-slot descriptors (56x56 px cells at 224x224) tolerant to small camera shake."""
    x = torch.from_numpy(frames_u8).float().permute(0, 3, 1, 2) / 255.0
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    # Inside each 56x56 coarse cell, compute shift-tolerant stats (mean RGB, std RGB, |gx| mean, |gy| mean, 2x2 sub-means)
    feat = torch.cat([x - 0.5, gx.abs() * 3.0, gy.abs() * 3.0], dim=1)  # (F, 5, H, W)
    F_len, C, H, W = feat.shape
    ch, cw = H // grid, W // grid
    cells = feat.view(F_len, C, grid, ch, grid, cw).permute(0, 2, 4, 1, 3, 5).reshape(F_len, grid * grid, C, ch * cw)
    c_mean = cells.mean(dim=-1)
    c_std = cells.std(dim=-1)
    # Add coarse 2x2 sub-means inside each cell
    sub = F.adaptive_avg_pool2d(feat, (grid * 2, grid * 2))
    sub_cells = sub.view(F_len, C, grid, 2, grid, 2).permute(0, 2, 4, 1, 3, 5).reshape(F_len, grid * grid, C * 4)
    return torch.cat([c_mean, c_std, sub_cells], dim=-1)  # (F, 16, 30)


# ---------------------------------------------------------------------------
# Audit 1: BPE Text Baseline
# ---------------------------------------------------------------------------

def audit_bpe_text() -> Dict[str, Any]:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    text = TEXT_PATH.read_text()[:40000]
    toks = enc.encode(text, disallowed_special=())[:4096]
    torch.manual_seed(0)
    emb = F.normalize(torch.randn(50304, 64), dim=-1)
    u = emb[torch.tensor(toks, dtype=torch.long)]
    nu = causal_ema_novelty_1d(u, gamma=0.65)
    # Boundary mask: token right after punctuation/newline
    dec = [enc.decode([t]) for t in toks]
    ev = np.array([i > 0 and any(ch in dec[i - 1] for ch in (".", "\n", ";", ":")) for i in range(len(toks))])
    hd = ~ev
    hd[0] = False
    res = summarize_clock(nu, event_mask=ev, hold_mask=hd, kappa=1.0, deadzone=0.0)
    res["note"] = "Paper 1 trained 124M L0 mean_g=0.584 (1.71x), L7-10 mean_g=0.143 (7.0x), boundary lift 1.53-1.73x"
    return res


# ---------------------------------------------------------------------------
# Audit 2: Real Speech Audio (VoiceBank Clean vs Noisy + Speaking-Rate Invariance)
# ---------------------------------------------------------------------------

def audit_real_speech() -> Dict[str, Any]:
    clean_files = sorted(VOICEBANK_CLEAN.glob("*.wav"))[:24]
    rng = np.random.default_rng(0)

    # Concatenate 24 real utterances with realistic 0.4s-1.2s inter-utterance silences
    clean_chunks: List[np.ndarray] = []
    noisy_chunks: List[np.ndarray] = []
    for f in clean_files:
        wc = load_audio_pcm16k(f)
        wn = load_audio_pcm16k(VOICEBANK_NOISY / f.name)
        pause = int(rng.uniform(0.4, 1.2) * 16000)
        # Noisy pause uses quiet ambient noise floor matched to utterance tail
        tail_noise = wn[-min(1600, len(wn)):]
        noisy_pause = np.tile(tail_noise, pause // max(len(tail_noise), 1) + 1)[:pause]
        clean_chunks.extend([wc, np.zeros(pause, dtype=np.float32)])
        noisy_chunks.extend([wn, noisy_pause.astype(np.float32)])

    wav_clean = np.concatenate(clean_chunks)
    wav_noisy = np.concatenate(noisy_chunks)

    feat_c, db_c = log_mel_50hz(wav_clean)
    feat_n, db_n = log_mel_50hz(wav_noisy)

    # Define speech onset / active transition vs quiet/steady frames from clean energy
    thresh_db = np.percentile(db_c, 35)
    is_speech = db_c > thresh_db
    # Transition frames = speech onset/offset or strong spectral change (>p85 diff)
    spec_diff = torch.cat([torch.zeros(1), (feat_c[1:] - feat_c[:-1]).norm(dim=-1)]).numpy()
    ev_mask = spec_diff > np.percentile(spec_diff, 85)
    ev_mask[0] = False
    hd_mask = (~is_speech) & (~ev_mask)
    hd_mask[0] = False

    nu_c = causal_ema_novelty_1d(feat_c, gamma=0.65)
    nu_n = causal_ema_novelty_1d(feat_n, gamma=0.65)

    out: Dict[str, Any] = {
        "n_frames_50hz": int(len(feat_c)),
        "duration_sec": round(len(wav_clean) / 16000.0, 1),
        "clean_raw": summarize_clock(nu_c, ev_mask, hd_mask, kappa=2.0, deadzone=0.0),
        "clean_dz010": summarize_clock(nu_c, ev_mask, hd_mask, kappa=2.0, deadzone=0.10),
        "noisy_raw": summarize_clock(nu_n, ev_mask, hd_mask, kappa=2.0, deadzone=0.0),
        "noisy_dz015": summarize_clock(nu_n, ev_mask, hd_mask, kappa=2.0, deadzone=0.15),
    }

    # Speaking-rate invariance test: same 12 real clean utterances at 0.5x (slow), 1.0x, 1.5x (fast)
    rate_stats: Dict[str, Any] = {}
    for rate in (0.5, 1.0, 1.5):
        tot_frames = 0
        tot_ticks_raw = 0.0
        tot_ticks_dz = 0.0
        for f in clean_files[:12]:
            w = load_audio_pcm16k(f, atempo=rate)
            fm, _ = log_mel_50hz(w)
            nu_r = causal_ema_novelty_1d(fm, gamma=0.65)
            tot_frames += len(nu_r)
            tot_ticks_raw += float(ticks_from_nu(nu_r, kappa=2.0, deadzone=0.0).sum())
            tot_ticks_dz += float(ticks_from_nu(nu_r, kappa=2.0, deadzone=0.10).sum())
        rate_stats[f"rate_{rate:.1f}x"] = {
            "frames": tot_frames,
            "total_ticks_raw": round(tot_ticks_raw, 1),
            "total_ticks_dz010": round(tot_ticks_dz, 1),
        }
    # Ratio of total ticks at 0.5x (2x as many frames!) vs 1.0x:
    # Deterministic index RoPE = 2.00x; ideal rate-invariant clock = 1.00x!
    r05 = rate_stats["rate_0.5x"]
    r10 = rate_stats["rate_1.0x"]
    r15 = rate_stats["rate_1.5x"]
    rate_stats["frame_ratio_0.5x_vs_1.0x"] = round(r05["frames"] / r10["frames"], 2)
    rate_stats["clock_ratio_0.5x_vs_1.0x_raw"] = round(r05["total_ticks_raw"] / r10["total_ticks_raw"], 2)
    rate_stats["clock_ratio_0.5x_vs_1.0x_dz010"] = round(r05["total_ticks_dz010"] / r10["total_ticks_dz010"], 2)
    rate_stats["frame_ratio_1.5x_vs_1.0x"] = round(r15["frames"] / r10["frames"], 2)
    rate_stats["clock_ratio_1.5x_vs_1.0x_dz010"] = round(r15["total_ticks_dz010"] / r10["total_ticks_dz010"], 2)
    out["speaking_rate_invariance"] = rate_stats
    return out


# ---------------------------------------------------------------------------
# Audit 3: Real Music Audio (local MP3 tracks at 50 Hz)
# ---------------------------------------------------------------------------

def audit_real_music() -> Dict[str, Any]:
    tracks = sorted(MUSIC_DIR.glob("*.mp3"))[:4]
    all_nu = []
    for tr in tracks:
        w = load_audio_pcm16k(tr, max_sec=25.0)
        fm, _ = log_mel_50hz(w)
        all_nu.append(causal_ema_novelty_1d(fm, gamma=0.65))
    nu = torch.cat(all_nu, dim=0)
    return {
        "n_tracks": len(tracks),
        "n_frames_50hz": int(len(nu)),
        "raw": summarize_clock(nu, kappa=2.0, deadzone=0.0),
        "dz010": summarize_clock(nu, kappa=2.0, deadzone=0.10),
    }


# ---------------------------------------------------------------------------
# Audit 4: Real GUI / App Screen Recording (lossless vs H.264 + blinking cursor)
# ---------------------------------------------------------------------------

def audit_real_gui() -> Dict[str, Any]:
    gui_paths = sorted(GUI_DIR.glob("pinyin-chat-*.png"))
    imgs = [load_rgb_image(p, size=224) for p in gui_paths]
    # Build a 120-frame (30s @ 4fps) realistic GUI trajectory:
    # hold each UI screen for 15-25 frames (idle reading / loading), with a blinking cursor
    # (8x14 px bar toggling every 2 frames) in the input bar on half the holds, then click -> next screen!
    rng = np.random.default_rng(7)
    frames_clean: List[np.ndarray] = []
    frames_cursor: List[np.ndarray] = []
    ev_flags: List[bool] = []
    hd_flags: List[bool] = []
    for idx, im in enumerate(imgs):
        dwell = int(rng.integers(14, 24))
        for d in range(dwell):
            frames_clean.append(im.copy())
            im_c = im.copy()
            if d % 2 == 1:
                # Blinking text cursor bar near bottom-left input box (small 12x4 px toggle)
                im_c[200:214, 30:34, :] = 255 - im_c[200:214, 30:34, :]
            frames_cursor.append(im_c)
            ev_flags.append(idx > 0 and d == 0)
            hd_flags.append(d >= 3)

    arr_clean = np.stack(frames_clean, axis=0)
    arr_h264 = roundtrip_h264(arr_clean, crf=28, fps=4)
    arr_cursor_h264 = roundtrip_h264(np.stack(frames_cursor, axis=0), crf=28, fps=4)
    ev = np.array(ev_flags)
    hd = np.array(hd_flags)

    out: Dict[str, Any] = {"n_screens": len(imgs), "n_frames": len(arr_clean), "n_events": int(ev.sum())}
    for tag, vid in [
        ("gui_lossless", arr_clean),
        ("gui_h264_crf28", arr_h264),
        ("gui_cursor_blink_h264", arr_cursor_h264),
    ]:
        patches, g_emb = extract_patch_features(vid, grid=16)
        nu_slot = causal_slot_ema_novelty(patches, gamma=0.65, pool="rms")
        nu_glob = causal_ema_novelty_1d(g_emb, gamma=0.65)
        out[tag] = {
            "slot16_raw": summarize_clock(nu_slot, ev, hd, kappa=2.0, deadzone=0.0),
            "slot16_dz005": summarize_clock(nu_slot, ev, hd, kappa=2.0, deadzone=0.05),
            "global_raw": summarize_clock(nu_glob, ev, hd, kappa=2.0, deadzone=0.0),
        }
    return out


# ---------------------------------------------------------------------------
# Audit 5: Real Photographic Video — Camera-Jitter, Sensor Noise, Pan, Flicker
# ---------------------------------------------------------------------------

def _shift_crop(img_big: np.ndarray, dx: int, dy: int, size: int = 224) -> np.ndarray:
    H, W, _ = img_big.shape
    cx = (W - size) // 2 + dx
    cy = (H - size) // 2 + dy
    cx = max(0, min(W - size, cx))
    cy = max(0, min(H - size, cy))
    return img_big[cy : cy + size, cx : cx + size].copy()


def audit_video_camera_jitter() -> Dict[str, Any]:
    photo_paths = sorted(PHOTO_DIR.glob("*.jpg"))[:6]
    # Load at 320x320 so we have +-48 px margin for real handheld shake and panning without padding
    big_imgs = [load_rgb_image(p, size=320) for p in photo_paths]
    rng = np.random.default_rng(11)
    dwells = [20] * len(big_imgs)  # 6 scenes x 20 frames = 120 frames
    ev = np.array([f > 0 and (f % 20 == 0) for f in range(120)])
    hd = np.array([(f % 20) >= 3 for f in range(120)])

    regimes: Dict[str, np.ndarray] = {}

    # 1. Static tripod camera + real sensor noise (sigma=3/255) + H.264 crf=28
    frames = []
    for im in big_imgs:
        base = _shift_crop(im, 0, 0)
        for _ in range(20):
            noisy = np.clip(base.astype(np.float32) + rng.normal(0, 3.0, base.shape), 0, 255).astype(np.uint8)
            frames.append(noisy)
    regimes["static_tripod_h264"] = roundtrip_h264(np.stack(frames), crf=28)

    # 2. Mild handheld camera shake (+-2 px random walk/jitter + sensor noise + H.264)
    frames = []
    for im in big_imgs:
        for _ in range(20):
            dx, dy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            crop = _shift_crop(im, dx, dy)
            noisy = np.clip(crop.astype(np.float32) + rng.normal(0, 3.0, crop.shape), 0, 255).astype(np.uint8)
            frames.append(noisy)
    regimes["handheld_jitter_2px_h264"] = roundtrip_h264(np.stack(frames), crf=28)

    # 3. Heavy handheld camera shake (+-6 px random jitter + sensor noise + H.264)
    frames = []
    for im in big_imgs:
        for _ in range(20):
            dx, dy = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
            crop = _shift_crop(im, dx, dy)
            noisy = np.clip(crop.astype(np.float32) + rng.normal(0, 3.0, crop.shape), 0, 255).astype(np.uint8)
            frames.append(noisy)
    regimes["handheld_jitter_6px_h264"] = roundtrip_h264(np.stack(frames), crf=28)

    # 4. Continuous smooth camera pan (3 px/frame across scene) + scene cuts + H.264
    frames = []
    for im in big_imgs:
        for d in range(20):
            dx = -30 + 3 * d
            crop = _shift_crop(im, dx, 0)
            frames.append(crop)
    regimes["smooth_pan_3px_h264"] = roundtrip_h264(np.stack(frames), crf=28)

    # 5. Exposure / lighting flicker (+-8% ambient brightness oscillation) + H.264
    frames = []
    for im in big_imgs:
        base = _shift_crop(im, 0, 0).astype(np.float32)
        for d in range(20):
            gain = 1.0 + 0.08 * math.sin(0.9 * d)
            frames.append(np.clip(base * gain, 0, 255).astype(np.uint8))
    regimes["lighting_flicker_8pct_h264"] = roundtrip_h264(np.stack(frames), crf=28)

    # 6. Static tripod + small localized object move (24x24 patch moves across scene midway through hold!)
    frames_obj = []
    ev_obj = []
    hd_obj = []
    for s_idx, im in enumerate(big_imgs):
        base = _shift_crop(im, 0, 0)
        obj_patch = _shift_crop(big_imgs[(s_idx + 1) % len(big_imgs)], 0, 0)[80:104, 80:104].copy()
        for d in range(20):
            fr = base.copy()
            if d < 10:
                fr[40:64, 40:64] = obj_patch
            else:
                fr[140:164, 150:174] = obj_patch  # object jumps across frame at d==10!
            noisy = np.clip(fr.astype(np.float32) + rng.normal(0, 2.5, fr.shape), 0, 255).astype(np.uint8)
            frames_obj.append(noisy)
            ev_obj.append(d == 10)  # specifically test sensitivity to the SMALL object move!
            hd_obj.append((3 <= d <= 9) or (13 <= d <= 19))
    vid_obj = roundtrip_h264(np.stack(frames_obj), crf=28)

    out: Dict[str, Any] = {"n_scenes": len(big_imgs), "n_frames": 120}
    for name, vid in regimes.items():
        p16, g_emb = extract_patch_features(vid, grid=16)
        p4 = extract_coarse_slot_patches(vid, grid=4)
        nu_s16 = causal_slot_ema_novelty(p16, gamma=0.65, pool="rms")
        nu_s4 = causal_slot_ema_novelty(p4, gamma=0.65, pool="rms")
        nu_g = causal_ema_novelty_1d(g_emb, gamma=0.65)
        out[name] = {
            "slot16_raw": summarize_clock(nu_s16, ev, hd, kappa=2.0, deadzone=0.0),
            "slot16_dz012": summarize_clock(nu_s16, ev, hd, kappa=2.0, deadzone=0.12),
            "coarse4_raw": summarize_clock(nu_s4, ev, hd, kappa=2.0, deadzone=0.0),
            "coarse4_dz008": summarize_clock(nu_s4, ev, hd, kappa=2.0, deadzone=0.08),
            "global_raw": summarize_clock(nu_g, ev, hd, kappa=2.0, deadzone=0.0),
        }

    # Small localized object move sensitivity test (does global/coarse miss small local moves?)
    p16, g_emb = extract_patch_features(vid_obj, grid=16)
    p4 = extract_coarse_slot_patches(vid_obj, grid=4)
    ev_o = np.array(ev_obj)
    hd_o = np.array(hd_obj)
    out["small_object_move_24px_h264"] = {
        "slot16_raw": summarize_clock(causal_slot_ema_novelty(p16, gamma=0.65, pool="rms"), ev_o, hd_o, kappa=2.0, deadzone=0.0),
        "slot16_dz012": summarize_clock(causal_slot_ema_novelty(p16, gamma=0.65, pool="rms"), ev_o, hd_o, kappa=2.0, deadzone=0.12),
        "coarse4_raw": summarize_clock(causal_slot_ema_novelty(p4, gamma=0.65, pool="rms"), ev_o, hd_o, kappa=2.0, deadzone=0.0),
        "coarse4_dz008": summarize_clock(causal_slot_ema_novelty(p4, gamma=0.65, pool="rms"), ev_o, hd_o, kappa=2.0, deadzone=0.08),
        "global_raw": summarize_clock(causal_ema_novelty_1d(g_emb, gamma=0.65), ev_o, hd_o, kappa=2.0, deadzone=0.0),
    }
    return out


def main() -> None:
    results = {
        "bpe_text": audit_bpe_text(),
        "real_speech": audit_real_speech(),
        "real_music": audit_real_music(),
        "real_gui": audit_real_gui(),
        "video_camera_jitter": audit_video_camera_jitter(),
    }

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_stream_audit.json").write_text(json.dumps(results, indent=2))

    # Build concise Markdown summary table
    lines: List[str] = []
    lines.append("# Real-Stream Novelty & Camera-Jitter Audit (`$0`, 100% Local Data)\n")

    lines.append("## 1. Cross-Modality Compression & Event-Spike SNR\n")
    lines.append("| Modality / Stream | Operator | Mean `ν` | Quiet (`ν<0.15`) | Hold `g` ↓ | Event `g` ↑ | Spike SNR ↑ | Clock Compression ↑ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    def row(label: str, op: str, d: Dict[str, Any]) -> str:
        hg = f"{d['hold_g']:.3f}" if "hold_g" in d else "—"
        eg = f"{d['event_g']:.3f}" if "event_g" in d else "—"
        snr = f"{d['spike_snr_g']:.1f}×" if "spike_snr_g" in d else "—"
        return f"| {label} | `{op}` | `{d['mean_nu']:.3f}` | `{d['frac_quiet_nu_lt_015']:.1%}` | `{hg}` | `{eg}` | **`{snr}`** | **`{d['compression_x']:.2f}×`** |"

    lines.append(row("BPE Text (`PAPER.md`, unfitted emb)", "1D EMA raw", results["bpe_text"]))
    sp = results["real_speech"]
    lines.append(row("Real Speech Clean (VoiceBank, 50 Hz)", "1D EMA raw", sp["clean_raw"]))
    lines.append(row("Real Speech Clean (VoiceBank, 50 Hz)", "1D EMA dz=0.10", sp["clean_dz010"]))
    lines.append(row("Real Speech Noisy (VoiceBank, 50 Hz)", "1D EMA raw", sp["noisy_raw"]))
    lines.append(row("Real Speech Noisy (VoiceBank, 50 Hz)", "1D EMA dz=0.15", sp["noisy_dz015"]))
    lines.append(row("Real Music (4 local tracks, 50 Hz)", "1D EMA dz=0.10", results["real_music"]["dz010"]))

    gui = results["real_gui"]
    lines.append(row("Real GUI App (lossless, 6 screens)", "slot16 raw", gui["gui_lossless"]["slot16_raw"]))
    lines.append(row("Real GUI App (H.264 crf=28)", "slot16 raw", gui["gui_h264_crf28"]["slot16_raw"]))
    lines.append(row("Real GUI App (blinking cursor + H.264)", "slot16 raw", gui["gui_cursor_blink_h264"]["slot16_raw"]))
    lines.append(row("Real GUI App (blinking cursor + H.264)", "slot16 dz=0.05", gui["gui_cursor_blink_h264"]["slot16_dz005"]))
    lines.append(row("Real GUI App (blinking cursor + H.264)", "global raw", gui["gui_cursor_blink_h264"]["global_raw"]))
    lines.append("")

    lines.append("## 2. Real Speech Speaking-Rate Invariance (`0.5×` Slow vs. `1.0×` vs. `1.5×` Fast, `12` VoiceBank Utterances)\n")
    sr = sp["speaking_rate_invariance"]
    lines.append("| Speed | Raw 50 Hz Frames (RoPE ratio) | EMA Ticks raw (ratio vs `1.0×`) | EMA Ticks `dz=0.10` (ratio vs `1.0×`) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| `0.5×` (2× slower) | `{sr['rate_0.5x']['frames']}` (`{sr['frame_ratio_0.5x_vs_1.0x']:.2f}×`) | "
        f"`{sr['rate_0.5x']['total_ticks_raw']}` (**`{sr['clock_ratio_0.5x_vs_1.0x_raw']:.2f}×`**) | "
        f"`{sr['rate_0.5x']['total_ticks_dz010']}` (**`{sr['clock_ratio_0.5x_vs_1.0x_dz010']:.2f}×`**) |"
    )
    lines.append(
        f"| `1.0×` (normal) | `{sr['rate_1.0x']['frames']}` (`1.00×`) | "
        f"`{sr['rate_1.0x']['total_ticks_raw']}` (`1.00×`) | `{sr['rate_1.0x']['total_ticks_dz010']}` (`1.00×`) |"
    )
    lines.append(
        f"| `1.5×` (1.5× faster) | `{sr['rate_1.5x']['frames']}` (`{sr['frame_ratio_1.5x_vs_1.0x']:.2f}×`) | "
        f"`{sr['rate_1.5x']['total_ticks_raw']}` (`{sr['rate_1.5x']['total_ticks_raw']/sr['rate_1.0x']['total_ticks_raw']:.2f}×`) | "
        f"`{sr['rate_1.5x']['total_ticks_dz010']}` (**`{sr['clock_ratio_1.5x_vs_1.0x_dz010']:.2f}×`**) |"
    )
    lines.append("")

    lines.append("## 3. Video Camera-Jitter, Pan, Flicker, & Small-Object-Move Audit (Real Photos + H.264 `crf=28`)\n")
    lines.append("| Video Regime | `slot16` raw (Hold `g` / SNR / Comp) | `slot16` `dz=0.12` (Hold `g` / SNR / Comp) | `coarse4` raw (Hold `g` / SNR / Comp) | `coarse4` `dz=0.08` (Hold `g` / SNR / Comp) | `global` raw (Hold `g` / SNR / Comp) |")
    lines.append("|---|---|---|---|---|---|")
    vj = results["video_camera_jitter"]
    for reg in [
        "static_tripod_h264",
        "handheld_jitter_2px_h264",
        "handheld_jitter_6px_h264",
        "smooth_pan_3px_h264",
        "lighting_flicker_8pct_h264",
        "small_object_move_24px_h264",
    ]:
        r = vj[reg]
        def cell(d: Dict[str, Any]) -> str:
            return f"`{d['hold_g']:.3f}` / **`{d['spike_snr_g']:.1f}×`** / `{d['compression_x']:.1f}×`"
        lines.append(
            f"| `{reg}` | {cell(r['slot16_raw'])} | {cell(r['slot16_dz012'])} | "
            f"{cell(r['coarse4_raw'])} | {cell(r['coarse4_dz008'])} | {cell(r['global_raw'])} |"
        )

    md = "\n".join(lines) + "\n"
    (out_dir / "real_stream_audit.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
