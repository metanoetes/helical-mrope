"""Deterministic helpers for Stage 17 TMLR Fresh Held-Out DROID Test & Dual Uncertainty.

All helpers are pure CPU/PyTorch functions shared between `modal_stage17_tmlr_fresh_test.py`
and `tests/test_stage17_fresh_test.py` so split disjointness, coherent 2x2 occluded-region
swaps, abrupt scene-change stitching, and episode-level paired bootstrap CIs are unit-tested
before launching any Modal H100 run.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


def _sha256_int_list(ids: Sequence[int]) -> str:
    payload = ",".join(str(int(x)) for x in sorted(int(v) for v in ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_fresh_disjoint_split(
    episodes: Sequence[Dict[str, Any]],
    n_prior_val: int = 64,
    n_fresh_test: int = 64,
    min_length: int = 160,
    perm_seed: int = 2026,
) -> Dict[str, Any]:
    """Partition `is_val=True` episodes (`length >= min_length`) into prior Val-64 vs. strictly fresh test pool.

    Enforces hard disjointness assertions against BOTH `train_eps` (`is_val=False`) and
    `prior_val64` (`perm[:64]`, used in Stages 8-16), and emits a SHA-256 split manifest.
    """
    train_ids = {int(e["episode_index"]) for e in episodes if not e["is_val"]}
    val_long = [e for e in episodes if e["is_val"] and int(e["length"]) >= min_length]
    if len(val_long) < n_prior_val + n_fresh_test:
        raise ValueError(
            f"Need at least {n_prior_val + n_fresh_test} val episodes with length >= {min_length}, got {len(val_long)}"
        )

    perm = np.random.default_rng(perm_seed).permutation(len(val_long))
    prior_val64 = [val_long[int(i)] for i in perm[:n_prior_val]]
    fresh_pool = [val_long[int(i)] for i in perm[n_prior_val:]]
    fresh_test_64 = fresh_pool[:n_fresh_test]

    prior_ids = {int(e["episode_index"]) for e in prior_val64}
    fresh_pool_ids = {int(e["episode_index"]) for e in fresh_pool}
    fresh_test_ids = {int(e["episode_index"]) for e in fresh_test_64}

    assert train_ids.isdisjoint(fresh_pool_ids), "Fresh pool overlaps training episodes!"
    assert prior_ids.isdisjoint(fresh_pool_ids), "Fresh pool overlaps prior Val-64 episodes!"
    assert len(fresh_test_ids) == n_fresh_test, "Duplicate episode indices inside fresh_test_64!"

    manifest = {
        "perm_seed": int(perm_seed),
        "min_length": int(min_length),
        "n_train_eps": len(train_ids),
        "n_val_long_total": len(val_long),
        "n_prior_val64": len(prior_val64),
        "n_fresh_pool": len(fresh_pool),
        "n_fresh_test64": len(fresh_test_64),
        "prior_val64_ep_indices": [int(e["episode_index"]) for e in prior_val64],
        "fresh_test64_ep_indices": [int(e["episode_index"]) for e in fresh_test_64],
        "prior_val64_sha256": _sha256_int_list(prior_ids),
        "fresh_test64_sha256": _sha256_int_list(fresh_test_ids),
        "fresh_pool_sha256": _sha256_int_list(fresh_pool_ids),
        "disjoint_from_train": True,
        "disjoint_from_prior_val64": True,
    }
    return {
        "prior_val64": prior_val64,
        "fresh_pool": fresh_pool,
        "fresh_test_64": fresh_test_64,
        "manifest": manifest,
    }


def mine_coherent_region_swaps(
    clips_144: torch.Tensor,
    n_cases: int = 64,
    grid_hw: Tuple[int, int] = (8, 8),
    block_hw: Tuple[int, int] = (2, 2),
    min_active_patches: int = 3,
    min_gap: int = 24,
    exclude_sink_frames: int = 2,
    f_min: int = 32,
    f_max: int = 136,
    seed: int = 17000,
) -> List[Dict[str, Any]]:
    """Mine coherent multi-patch (`2x2`) occluded-region reappearance cases from `clips_144` `(N, F*P)`.

    A candidate `(clip, frame f, r0, c0)` qualifies when at least `min_active_patches` patches inside
    the contiguous `block_hw` spatial region reappear at frame `f` after complete absence throughout
    both `[0, exclude_sink_frames)` and the recent occlusion window `[f - min_gap, f)` while having
    appeared in distant history `[exclude_sink_frames, f - min_gap)`. Each qualifying block is paired
    with a coherent `block_hw` donor block from a distinct clip whose tokens never occur at those
    patch sites anywhere in `[0, f)`.
    """
    H, W = grid_hw
    bh, bw = block_hw
    P = H * W
    N = int(clips_144.shape[0])
    F_len = int(clips_144.shape[1]) // P
    cf = clips_144.view(N, F_len, P).cpu()

    f_hi = min(f_max, F_len - 1)
    rng = np.random.default_rng(seed)
    blocks: List[Tuple[int, int, List[int]]] = []
    for r0 in range(H - bh + 1):
        for c0 in range(W - bw + 1):
            p_idxs = [(r0 + dr) * W + (c0 + dc) for dr in range(bh) for dc in range(bw)]
            blocks.append((r0, c0, p_idxs))

    candidates: List[Tuple[int, int, int, int, List[int], List[int]]] = []
    for c_i in range(N):
        for f_i in range(max(f_min, exclude_sink_frames + min_gap + 1), f_hi + 1):
            for r0, c0, p_idxs in blocks:
                active_p: List[int] = []
                active_a: List[int] = []
                for p_i in p_idxs:
                    tok_a = int(cf[c_i, f_i, p_i].item())
                    pref = cf[c_i, :f_i, p_i]
                    if (
                        (not bool((pref[:exclude_sink_frames] == tok_a).any().item()))
                        and (not bool((pref[f_i - min_gap : f_i] == tok_a).any().item()))
                        and bool((pref[exclude_sink_frames : f_i - min_gap] == tok_a).any().item())
                    ):
                        active_p.append(p_i)
                        active_a.append(tok_a)
                if len(active_p) >= min_active_patches:
                    candidates.append((c_i, f_i, r0, c0, active_p, active_a))

    order = rng.permutation(len(candidates)) if candidates else []
    cases: List[Dict[str, Any]] = []
    used_cf = set()
    for idx in order:
        c_i, f_i, r0, c0, active_p, active_a = candidates[int(idx)]
        if (c_i, f_i) in used_cf:
            continue
        donor_ap: List[int] | None = None
        donor_clip = -1
        for off_c in range(1, N):
            dc = (c_i + off_c) % N
            for df in (10, 20, 30, 5):
                if df >= F_len:
                    continue
                cand_ap = [int(cf[dc, df, p_i].item()) for p_i in active_p]
                ok = True
                for p_i, ta, tap in zip(active_p, active_a, cand_ap):
                    if tap == ta or bool((cf[c_i, :f_i, p_i] == tap).any().item()):
                        ok = False
                        break
                if ok:
                    donor_ap = cand_ap
                    donor_clip = dc
                    break
            if donor_ap is not None:
                break
        if donor_ap is None:
            continue
        used_cf.add((c_i, f_i))
        cases.append(
            {
                "c": c_i,
                "f": f_i,
                "r0": r0,
                "c0": c0,
                "patches": active_p,
                "A_tokens": active_a,
                "A_prime_tokens": donor_ap,
                "donor_c": donor_clip,
                "min_gap": min_gap,
                "exclude_sink_frames": exclude_sink_frames,
            }
        )
        if len(cases) >= n_cases:
            break
    return cases


def apply_coherent_region_swap(
    clip_row: torch.Tensor,
    case: Dict[str, Any],
    patches_per_frame: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(x_orig, x_swap)` truncated to `f + 1` frames with distant active `2x2` patches swapped."""
    f_i = int(case["f"])
    min_gap = int(case.get("min_gap", 24))
    excl = int(case.get("exclude_sink_frames", 2))
    nf = f_i + 1
    x_orig = clip_row[: nf * patches_per_frame].clone()
    x_swap = x_orig.clone()
    xf = x_swap.view(nf, patches_per_frame)
    for p_i, tok_a, tok_ap in zip(case["patches"], case["A_tokens"], case["A_prime_tokens"]):
        m = xf[excl : f_i - min_gap, p_i] == int(tok_a)
        xf[excl : f_i - min_gap, p_i] = torch.where(
            m, torch.tensor(int(tok_ap), dtype=xf.dtype), xf[excl : f_i - min_gap, p_i]
        )
    return x_orig, x_swap


def build_scene_change_clips(
    fresh_eps: Sequence[Dict[str, Any]],
    all_tokens: torch.Tensor,
    all_actions: torch.Tensor,
    n_pairs: int = 32,
    f_a1: int = 48,
    f_b: int = 32,
    f_a2: int = 16,
    stride: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
    """Stitch disjoint fresh episode pairs `(Scene A[:f_a1], Scene B[:f_b], Scene A[f_a1:f_a1+f_a2])`.

    Returns `(tokens_flat, u_drive_seq, pair_ep_ids)` with `u_drive` shifted causally by 1 frame
    and zeroed across the two abrupt scene-cut transitions (`f = f_a1` and `f = f_a1 + f_b`) so
    no spurious cross-episode command delta leaks across cuts.
    """
    n_avail = len(fresh_eps)
    if n_avail < 2 * n_pairs:
        raise ValueError(f"Need at least {2 * n_pairs} fresh episodes for disjoint SceneChange pairs, got {n_avail}")

    tok_rows, u_rows = [], []
    pair_ids: List[Tuple[int, int]] = []
    span_a = (f_a1 + f_a2 - 1) * stride + 1
    span_b = (f_b - 1) * stride + 1

    for i in range(n_pairs):
        ea = fresh_eps[i]
        eb = fresh_eps[i + n_pairs]
        assert int(ea["episode_index"]) != int(eb["episode_index"]), "Scene-change pair must be distinct episodes!"
        ta = all_tokens[ea["offset"] : ea["offset"] + span_a : stride]
        tb = all_tokens[eb["offset"] : eb["offset"] + span_b : stride]
        aa = all_actions[ea["offset"] : ea["offset"] + span_a : stride]
        ab = all_actions[eb["offset"] : eb["offset"] + span_b : stride]

        tok_seq = torch.cat([ta[:f_a1], tb[:f_b], ta[f_a1 : f_a1 + f_a2]], dim=0)
        act_raw = torch.cat([aa[:f_a1], ab[:f_b], aa[f_a1 : f_a1 + f_a2]], dim=0)
        # Causal shift within each contiguous segment so cut frames hold zero command delta
        u_a1 = torch.cat([aa[:1], aa[: f_a1 - 1]], dim=0)
        u_b = torch.cat([ab[:1], ab[: f_b - 1]], dim=0)
        u_a2 = torch.cat([aa[f_a1 - 1 : f_a1], aa[f_a1 : f_a1 + f_a2 - 1]], dim=0)
        u_seq = torch.cat([u_a1, u_b, u_a2], dim=0)
        assert u_seq.shape[0] == f_a1 + f_b + f_a2
        assert tok_seq.shape[0] == f_a1 + f_b + f_a2
        _ = act_raw
        tok_rows.append(tok_seq.reshape(-1))
        u_rows.append(u_seq)
        pair_ids.append((int(ea["episode_index"]), int(eb["episode_index"])))

    return torch.stack(tok_rows, dim=0).to(torch.long), torch.stack(u_rows, dim=0), pair_ids


def patch_change_evict_mask(
    clips_flat: torch.Tensor,
    n_frames: int,
    patches_per_frame: int = 64,
) -> torch.Tensor:
    """Build `(B, T)` bool `external_evict_mask` for `PatchChangeEvict` (`True` = unchanged patch vs. prior frame)."""
    B = int(clips_flat.shape[0])
    cf = clips_flat.view(B, n_frames, patches_per_frame)
    ev = torch.zeros((B, n_frames, patches_per_frame), dtype=torch.bool, device=clips_flat.device)
    if n_frames > 1:
        ev[:, 1:, :] = cf[:, 1:, :] == cf[:, :-1, :]
    return ev.reshape(B, n_frames * patches_per_frame)


def paired_episode_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 202617,
) -> Dict[str, float]:
    """Compute paired per-episode bootstrap 95% CI for `mean(vals_a - vals_b)`."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"Expected non-empty matching 1D arrays, got {a.shape} and {b.shape}")
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n_episodes": int(n),
        "mean_diff": round(float(diff.mean()), 5),
        "se": round(se, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
    }


def seed_mean_sd_ci(vals: Sequence[float]) -> Dict[str, float]:
    """Compute mean, sample SD (`ddof=1`), and exact Student-t 95% CI over training seeds."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    if n < 2:
        return {"n_seeds": n, "mean": round(m, 5), "sd": 0.0, "ci95_lo": round(m, 5), "ci95_hi": round(m, 5)}
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(n)
    # Exact two-sided t_{0.975, df} for common small seed counts (n=2..5)
    t_table = {1: 12.7062047, 2: 4.3026527, 3: 3.1824463, 4: 2.7764451}
    t_crit = t_table.get(n - 1, 1.959964)
    return {
        "n_seeds": int(n),
        "mean": round(m, 5),
        "sd": round(sd, 5),
        "ci95_lo": round(m - t_crit * se, 5),
        "ci95_hi": round(m + t_crit * se, 5),
    }
