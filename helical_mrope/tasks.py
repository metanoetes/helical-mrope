"""2D+T Visual Grid-World benchmarks (2x3 frames, 6 patches/frame) for Helical M-RoPE v2 kill-gate.

All content symbols (keys, target DOWN values, horizontal distractors, and repeated frame
backgrounds) come from the exact same visual symbol vocabulary [0..15] so stateless token-ID
filters cannot cheat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

GRID_H = 2
GRID_W = 3
PATCHES_PER_FRAME = GRID_H * GRID_W

# Benchmark 1 (visual_kv_overwrite) vocabulary
OVERWRITE_CONTENT_VOCAB = 16
OVERWRITE_QUERY_TOK = 16
OVERWRITE_VOCAB = 17
OVERWRITE_N_CLASSES = OVERWRITE_CONTENT_VOCAB

# Benchmark 2 (visual_bandpass_offset) vocabulary
BANDPASS_CONTENT_VOCAB = 16
BANDPASS_LANDMARK_TOK = 16
BANDPASS_OFFSET_BASE = 17  # 17..22 = OFFSET_1 .. OFFSET_6
BANDPASS_VOCAB = 23
BANDPASS_N_CLASSES = BANDPASS_CONTENT_VOCAB


def _distribute_extra_frames(extra: int, n_events: int, rng: np.random.Generator) -> np.ndarray:
    """Random composition partition of `extra >= 0` frames across `n_events >= 1` events."""
    if extra <= 0:
        return np.zeros(n_events, dtype=np.int64)
    if n_events == 1:
        return np.array([extra], dtype=np.int64)
    cuts = np.sort(rng.integers(0, extra + 1, size=n_events - 1))
    return np.diff(np.concatenate(([0], cuts, [extra])))


def _build_2x3_frame(key_tok: int, col: int, v_down: int, d_horiz: int, bg_tok: int) -> np.ndarray:
    """Render a 2x3 frame: key at (0, col), target DOWN at (1, col), horiz distractor, repeated bg."""
    frame = np.full((GRID_H, GRID_W), bg_tok, dtype=np.int64)
    frame[0, col] = key_tok
    frame[1, col] = v_down
    frame[0, (col + 1) % GRID_W] = d_horiz
    return frame.reshape(-1)


@dataclass
class VisualOverwriteBatch:
    x: torch.Tensor
    y: torch.Tensor
    n_frames: int
    is_overwritten: torch.Tensor
    stale_vals: List[List[int]]
    q_positions: Optional[torch.Tensor] = None


def generate_visual_kv_overwrite_batch(
    batch_size: int,
    n_updates: int,
    n_frames: int,
    rng: np.random.Generator,
    n_keys: int = 4,
    query_split: str = "mixed",  # "mixed" | "overwritten" | "untouched" | "spatial_lastframe"
    n_queries: int = 1,
    device: str = "cpu",
) -> VisualOverwriteBatch:
    """Benchmark 1: 2D+T Visual State-Overwrite, Untouched Retention, & Spatial Neighbor Binding.

    - `n_keys = 4` (2 active/overwritten, 2 untouched) drawn from shared content vocab [0..15].
    - Each event renders a 2x3 frame with `key` at random column `c in {0, 1, 2}`, target value
      directly below at `(1, c)`, a distinct horizontal distractor at `(0, (c+1)%3)`, and repeated
      frame background `bg` on the remaining 3 cells.
    - Query `[QUERY, K]` asks for the latest value directly below `K`.
    """
    n_events = n_keys + n_updates
    assert n_frames >= n_events, f"n_frames ({n_frames}) must be >= n_events ({n_events})"
    half = n_keys // 2
    assert 1 <= n_queries <= n_keys

    vis_len = n_frames * PATCHES_PER_FRAME
    tail_len = 2 if n_queries == 1 else (3 * n_queries - 1)
    seq_len = vis_len + tail_len

    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, n_queries), dtype=np.int64)
    is_ov = np.zeros((batch_size, n_queries), dtype=bool)
    stale_list: List[List[int]] = []
    all_toks = np.arange(OVERWRITE_CONTENT_VOCAB)

    for b in range(batch_size):
        keys = rng.choice(all_toks, size=n_keys, replace=False)
        pool = np.setdiff1d(all_toks, keys, assume_unique=True)
        active_keys = [int(k) for k in keys[:half]]
        untouched_keys = [int(k) for k in keys[half:]]

        history: Dict[int, List[int]] = {}
        last_col: Dict[int, int] = {}
        prev_bg = -1

        init_keys = [int(keys[i]) for i in rng.permutation(n_keys)]
        upd_keys: List[int] = []
        if n_updates > 0:
            if n_updates >= half:
                upd_keys.extend([int(k) for k in rng.permutation(active_keys)])
                rem = n_updates - half
                if rem > 0:
                    upd_keys.extend([active_keys[int(i)] for i in rng.integers(0, half, size=rem)])
                rng.shuffle(upd_keys)
            else:
                upd_keys = [active_keys[int(i)] for i in rng.integers(0, half, size=n_updates)]

        event_keys = init_keys + upd_keys
        dwells = 1 + _distribute_extra_frames(n_frames - n_events, n_events, rng)

        frames_flat: List[np.ndarray] = []
        for ev_idx, ek in enumerate(event_keys):
            # Relocate column whenever overwriting an existing key
            if ek in last_col:
                col_cands = [c for c in range(GRID_W) if c != last_col[ek]]
                col = col_cands[int(rng.integers(0, len(col_cands)))]
            else:
                col = int(rng.integers(0, GRID_W))
            last_col[ek] = col

            bg_cands = pool[pool != prev_bg]
            bg_tok = int(bg_cands[int(rng.integers(0, len(bg_cands)))])
            prev_bg = bg_tok

            prior = set(history.get(ek, []))
            v_cands = [int(v) for v in pool if int(v) != bg_tok and int(v) not in prior]
            if not v_cands:
                # For very high n_updates (e.g. U=12) ensure distinct from immediate previous value
                last_v = history[ek][-1]
                v_cands = [int(v) for v in pool if int(v) != bg_tok and int(v) != last_v]
            v_down = v_cands[int(rng.integers(0, len(v_cands)))]
            history.setdefault(ek, []).append(v_down)

            d_cands = [int(v) for v in pool if int(v) != bg_tok and int(v) != v_down]
            d_horiz = d_cands[int(rng.integers(0, len(d_cands)))]

            f_arr = _build_2x3_frame(ek, col, v_down, d_horiz, bg_tok)
            for _ in range(int(dwells[ev_idx])):
                frames_flat.append(f_arr)

        vis_seq = np.concatenate(frames_flat, axis=0)
        assert vis_seq.shape[0] == vis_len
        last_ev_key = event_keys[-1]

        if n_queries == 1:
            if query_split == "spatial_lastframe":
                q_keys = [last_ev_key]
            elif query_split == "overwritten":
                q_keys = [active_keys[int(rng.integers(0, len(active_keys)))]]
            elif query_split == "untouched":
                q_keys = [untouched_keys[int(rng.integers(0, len(untouched_keys)))]]
            else:
                pool_k = active_keys if bool(rng.integers(0, 2) == 0) else untouched_keys
                q_keys = [pool_k[int(rng.integers(0, len(pool_k)))]]
        else:
            n_ov = n_queries // 2
            n_un = n_queries - n_ov
            ov_sel = rng.choice(active_keys, size=min(n_ov, len(active_keys)), replace=False)
            un_sel = rng.choice(untouched_keys, size=min(n_un, len(untouched_keys)), replace=False)
            q_keys = [int(k) for k in np.concatenate([ov_sel, un_sel])]
            rng.shuffle(q_keys)

        tail: List[int] = []
        first_stale: List[int] = []
        for qi, qk in enumerate(q_keys):
            hist = history[qk]
            target_val = hist[-1]
            tail.append(OVERWRITE_QUERY_TOK)
            tail.append(qk)
            ys[b, qi] = target_val
            is_ov[b, qi] = len(hist) >= 2
            if qi == 0:
                first_stale = [v for v in hist[:-1] if v != target_val]
            if qi < n_queries - 1:
                tail.append(target_val)

        xs[b, :vis_len] = vis_seq
        xs[b, vis_len:] = tail
        stale_list.append(first_stale)

    x_t = torch.from_numpy(xs).to(device=device, dtype=torch.long)
    if n_queries == 1:
        return VisualOverwriteBatch(
            x=x_t,
            y=torch.from_numpy(ys[:, 0]).to(device=device, dtype=torch.long),
            n_frames=n_frames,
            is_overwritten=torch.from_numpy(is_ov[:, 0]).to(device=device),
            stale_vals=stale_list,
            q_positions=None,
        )
    q_pos = torch.tensor([vis_len + 3 * q + 1 for q in range(n_queries)], device=device, dtype=torch.long)
    return VisualOverwriteBatch(
        x=x_t,
        y=torch.from_numpy(ys).to(device=device, dtype=torch.long),
        n_frames=n_frames,
        is_overwritten=torch.from_numpy(is_ov).to(device=device),
        stale_vals=stale_list,
        q_positions=q_pos,
    )


def generate_visual_skewed_dilution_batch(
    batch_size: int,
    idle_dwell: int,
    rng: np.random.Generator,
    mode: str = "hold_stale_overwrite",  # "hold_stale_overwrite" | "hold_last_distractor"
    n_updates: int = 4,
    n_keys: int = 4,
    query_split: str = "overwritten",  # used in hold_last_distractor ("overwritten" | "untouched")
    device: str = "cpu",
) -> VisualOverwriteBatch:
    """Zero-shot extreme skewed-dwell softmax-dilution benchmark (1-frame target vs K-frame static hold).

    - `mode="hold_stale_overwrite"`: Queries an overwritten key `K` whose penultimate (STALE) value
      `V_old` is held statically for `idle_dwell` consecutive frames (e.g. 100x), followed later by
      a single 1-frame flash of the fresh value `V_new` (same key `K`, new column, new value).
      All other events last 1 frame each. Directly exposes `+ln(idle_dwell)` stale-copy hijacking
      in Naive `beta=0` Helical M-RoPE!
    - `mode="hold_last_distractor"`: All early events (including the queried key's events) last 1
      frame each, while the final non-queried distractor scene is held statically for `idle_dwell`
      consecutive frames (100x–200x static wait after a 1-frame event).
    """
    if mode not in ("hold_stale_overwrite", "hold_last_distractor"):
        raise ValueError(f"Unknown mode {mode!r}")
    assert idle_dwell >= 2
    n_events = n_keys + n_updates
    n_frames = (n_events - 1) + idle_dwell
    half = n_keys // 2

    vis_len = n_frames * PATCHES_PER_FRAME
    seq_len = vis_len + 2

    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size,), dtype=np.int64)
    is_ov = np.zeros((batch_size,), dtype=bool)
    stale_list: List[List[int]] = []
    all_toks = np.arange(OVERWRITE_CONTENT_VOCAB)

    for b in range(batch_size):
        keys = rng.choice(all_toks, size=n_keys, replace=False)
        pool = np.setdiff1d(all_toks, keys, assume_unique=True)
        active_keys = [int(k) for k in keys[:half]]
        untouched_keys = [int(k) for k in keys[half:]]

        init_keys = [int(keys[i]) for i in rng.permutation(n_keys)]
        upd_keys: List[int] = []
        if n_updates >= half:
            upd_keys.extend([int(k) for k in rng.permutation(active_keys)])
            rem = n_updates - half
            if rem > 0:
                upd_keys.extend([active_keys[int(i)] for i in rng.integers(0, half, size=rem)])
            rng.shuffle(upd_keys)
        else:
            upd_keys = [active_keys[int(i)] for i in rng.integers(0, half, size=n_updates)]
        event_keys = init_keys + upd_keys

        if mode == "hold_stale_overwrite":
            q_key = active_keys[int(rng.integers(0, len(active_keys)))]
            occ = [i for i, ek in enumerate(event_keys) if ek == q_key]
            assert len(occ) >= 2
            held_ev_idx = occ[-2]  # penultimate (most recent STALE) occurrence of q_key!
        else:
            if query_split == "overwritten":
                cands = [k for k in active_keys if k != event_keys[-1]]
                if not cands:
                    # Swap last event with an earlier non-matching event so last event is a distractor
                    for sw in range(n_events - 2, -1, -1):
                        if event_keys[sw] != event_keys[-1]:
                            event_keys[sw], event_keys[-1] = event_keys[-1], event_keys[sw]
                            break
                    cands = [k for k in active_keys if k != event_keys[-1]]
                q_key = cands[int(rng.integers(0, len(cands)))]
            else:
                # Guarantee last event is NOT q_key (untouched keys only appear in init_keys anyway)
                cands = [k for k in untouched_keys if k != event_keys[-1]]
                q_key = cands[int(rng.integers(0, len(cands)))]
            held_ev_idx = n_events - 1

        dwells = np.ones(n_events, dtype=np.int64)
        dwells[held_ev_idx] = idle_dwell

        history: Dict[int, List[int]] = {}
        last_col: Dict[int, int] = {}
        prev_bg = -1
        frames_flat: List[np.ndarray] = []

        for ev_idx, ek in enumerate(event_keys):
            if ek in last_col:
                col_cands = [c for c in range(GRID_W) if c != last_col[ek]]
                col = col_cands[int(rng.integers(0, len(col_cands)))]
            else:
                col = int(rng.integers(0, GRID_W))
            last_col[ek] = col

            bg_cands = pool[pool != prev_bg]
            bg_tok = int(bg_cands[int(rng.integers(0, len(bg_cands)))])
            prev_bg = bg_tok

            prior = set(history.get(ek, []))
            v_cands = [int(v) for v in pool if int(v) != bg_tok and int(v) not in prior]
            if not v_cands:
                last_v = history[ek][-1]
                v_cands = [int(v) for v in pool if int(v) != bg_tok and int(v) != last_v]
            v_down = v_cands[int(rng.integers(0, len(v_cands)))]
            history.setdefault(ek, []).append(v_down)

            d_cands = [int(v) for v in pool if int(v) != bg_tok and int(v) != v_down]
            d_horiz = d_cands[int(rng.integers(0, len(d_cands)))]

            f_arr = _build_2x3_frame(ek, col, v_down, d_horiz, bg_tok)
            for _ in range(int(dwells[ev_idx])):
                frames_flat.append(f_arr)

        vis_seq = np.concatenate(frames_flat, axis=0)
        assert vis_seq.shape[0] == vis_len
        hist = history[q_key]
        target_val = hist[-1]
        xs[b, :vis_len] = vis_seq
        xs[b, vis_len] = OVERWRITE_QUERY_TOK
        xs[b, vis_len + 1] = q_key
        ys[b] = target_val
        is_ov[b] = len(hist) >= 2
        stale_list.append([v for v in hist[:-1] if v != target_val])

    return VisualOverwriteBatch(
        x=torch.from_numpy(xs).to(device=device, dtype=torch.long),
        y=torch.from_numpy(ys).to(device=device, dtype=torch.long),
        n_frames=n_frames,
        is_overwritten=torch.from_numpy(is_ov).to(device=device),
        stale_vals=stale_list,
        q_positions=None,
    )


@dataclass
class VisualBandpassBatch:
    x: torch.Tensor
    y: torch.Tensor
    k: torch.Tensor
    n_frames: int


def generate_visual_bandpass_batch(
    batch_size: int,
    n_frames: int,
    rng: np.random.Generator,
    n_events: int = 10,
    allowed_offsets: Tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    fixed_dwell: bool = False,
    skewed_idle_dwell: Optional[int] = None,
    device: str = "cpu",
) -> VisualBandpassBatch:
    """Benchmark 2: 2D+T Visual Semantic Event-Offset Recall on 2x3 frames.

    - `n_events = 10` distinct 2x3 scenes, each held statically via random composition to `n_frames`.
    - If `skewed_idle_dwell` is set (e.g. 91 -> total 100 frames), one non-target distractor scene
      is held for `skewed_idle_dwell` frames while all other 9 scenes (including target) last 1 frame.
    - In each scene `e`, `LANDMARK = 16` sits at random column `c in {0, 1, 2}`, target symbol `V_e`
      at `(1, c)`, horizontal distractor `d_e` at `(0, (c+1)%3)`, and repeated `bg_e != bg_{e-1}`
      on the remaining 3 cells (all from shared vocab [0..15]).
    - Single-token query `[OFFSET_k]` asks for `V_{n_events - 1 - k}` (`k` scene changes ago).
    """
    if skewed_idle_dwell is not None:
        n_frames = (n_events - 1) + int(skewed_idle_dwell)
    elif fixed_dwell:
        n_frames = n_events
    assert n_frames >= n_events
    vis_len = n_frames * PATCHES_PER_FRAME
    seq_len = vis_len + 1  # single token [OFFSET_k]

    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size,), dtype=np.int64)
    ks = np.empty((batch_size,), dtype=np.int64)
    all_syms = np.arange(BANDPASS_CONTENT_VOCAB)

    for b in range(batch_size):
        k = int(allowed_offsets[int(rng.integers(0, len(allowed_offsets)))])
        target_idx = n_events - 1 - k
        if skewed_idle_dwell is not None:
            dwells = np.ones(n_events, dtype=np.int64)
            idle_cands = [e for e in range(n_events) if e != target_idx]
            held_e = idle_cands[int(rng.integers(0, len(idle_cands)))]
            dwells[held_e] = int(skewed_idle_dwell)
        elif fixed_dwell:
            dwells = np.ones(n_events, dtype=np.int64)
        else:
            dwells = 1 + _distribute_extra_frames(n_frames - n_events, n_events, rng)

        targets: List[int] = []
        frames_flat: List[np.ndarray] = []
        prev_bg = -1

        for _ in range(n_events):
            col = int(rng.integers(0, GRID_W))
            bg_cands = all_syms[all_syms != prev_bg]
            bg_tok = int(bg_cands[int(rng.integers(0, len(bg_cands)))])
            prev_bg = bg_tok

            vals = rng.choice(all_syms[all_syms != bg_tok], size=2, replace=False)
            v_down, d_horiz = int(vals[0]), int(vals[1])
            targets.append(v_down)

            f_arr = _build_2x3_frame(BANDPASS_LANDMARK_TOK, col, v_down, d_horiz, bg_tok)
            for _ in range(int(dwells[len(targets) - 1])):
                frames_flat.append(f_arr)

        xs[b, :vis_len] = np.concatenate(frames_flat, axis=0)
        xs[b, vis_len] = BANDPASS_OFFSET_BASE + (k - 1)
        ys[b] = targets[target_idx]
        ks[b] = k

    return VisualBandpassBatch(
        x=torch.from_numpy(xs).to(device=device, dtype=torch.long),
        y=torch.from_numpy(ys).to(device=device, dtype=torch.long),
        k=torch.from_numpy(ks).to(device=device, dtype=torch.long),
        n_frames=n_frames,
    )
