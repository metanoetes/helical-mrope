"""Parallel local Apple M1 runner for the pre-registered Jacobian-Weighted Helical M-RoPE kill-gate."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from helical_mrope import (
    BANDPASS_N_CLASSES,
    BANDPASS_VOCAB,
    GRID_H,
    GRID_W,
    OVERWRITE_N_CLASSES,
    OVERWRITE_VOCAB,
    ToyMultimodalTransformer,
    generate_visual_bandpass_batch,
    generate_visual_kv_overwrite_batch,
    generate_visual_skewed_dilution_batch,
)

PATCHES_PER_FRAME = GRID_H * GRID_W

JACOBIAN_KILLGATE_ARMS: Tuple[str, ...] = (
    "standard_mrope",
    "videorope_lowfreq",
    "hope_hybrid_t",
    "temporal_fox",
    "helical_mrope_frame_qk",
    "jacobian_helical_frame_qk",
    "jacobian_helical_frame_tslicev",
)

EVICTABLE_ARMS = {
    "temporal_fox",
    "helical_mrope_frame_qk",
    "jacobian_helical_frame_qk",
    "jacobian_helical_frame_tslicev",
}


def set_seed(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


@torch.no_grad()
def evaluate_visual_kv_overwrite_and_skewed(
    model: ToyMultimodalTransformer,
    arm: str,
    device: str,
    n_eval: int = 512,
    evict_tau: float = 0.05,
) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 64

    # 1. Pure 2D spatial localization check on very last frame
    correct = 0
    total = 0
    for _ in range(n_eval // bs):
        ob = generate_visual_kv_overwrite_batch(
            bs, n_updates=4, n_frames=16, rng=eval_rng, query_split="spatial_lastframe", n_queries=1, device=device
        )
        logits, _ = model(ob.x, n_frames=ob.n_frames)
        correct += int((logits.argmax(dim=-1) == ob.y).sum().item())
        total += bs
    results["spatial_lastframe"] = round(correct / total, 4)

    # 2. Balanced ID + OOD variable-FPS + high-update overwrite & untouched splits
    conds = [
        ("id_F16", 4, 16),
        ("ood_fps4x_F64", 4, 64),
        ("ood_fps8x_F128", 4, 128),
        ("ood_updates12_F64", 12, 64),
    ]
    for label, n_upd, n_fr in conds:
        for split in ("overwritten", "untouched"):
            correct = 0
            stale_hits = 0
            total = 0
            for _ in range(n_eval // bs):
                ob = generate_visual_kv_overwrite_batch(
                    bs, n_updates=n_upd, n_frames=n_fr, rng=eval_rng, query_split=split, n_queries=1, device=device
                )
                logits, _ = model(ob.x, n_frames=ob.n_frames)
                preds = logits.argmax(dim=-1).cpu().tolist()
                ys = ob.y.cpu().tolist()
                for bi, (p, yt) in enumerate(zip(preds, ys)):
                    if p == yt:
                        correct += 1
                    elif p in ob.stale_vals[bi]:
                        stale_hits += 1
                    total += 1
            results[f"{label}_{split}_acc"] = round(correct / total, 4)
            if split == "overwritten":
                results[f"{label}_stale_err"] = round(stale_hits / total, 4)

    # 3. Zero-Shot Extreme Skewed-Dwell Softmax-Dilution Suite (NEVER seen during training!)
    skewed_specs = [
        ("skewed_stale_overwrite_100x", "hold_stale_overwrite", 100, "overwritten", True),
        ("skewed_hold_last_100x_over", "hold_last_distractor", 100, "overwritten", True),
        ("skewed_hold_last_100x_untouch", "hold_last_distractor", 100, "untouched", True),
        ("skewed_hold_last_200x_over", "hold_last_distractor", 200, "overwritten", False),
        ("skewed_hold_last_200x_untouch", "hold_last_distractor", 200, "untouched", False),
    ]
    can_evict = arm in EVICTABLE_ARMS
    for tag, mode, dwell, q_split, run_evict in skewed_specs:
        correct = 0
        stale_hits = 0
        correct_ev = 0
        logit_shifts: List[float] = []
        ret_fracs_l0: List[float] = []
        ret_fracs_l1: List[float] = []
        total = 0
        # Use smaller chunk for 200x (207 * 6 = 1244 tokens) to keep CPU peak RAM tiny
        cur_bs = 32 if dwell >= 200 else bs
        for _ in range(n_eval // cur_bs):
            ob = generate_visual_skewed_dilution_batch(
                cur_bs, idle_dwell=dwell, rng=eval_rng, mode=mode, n_updates=4, query_split=q_split, device=device
            )
            logits, _ = model(ob.x, n_frames=ob.n_frames)
            preds = logits.argmax(dim=-1).cpu().tolist()
            ys = ob.y.cpu().tolist()
            for bi, (p, yt) in enumerate(zip(preds, ys)):
                if p == yt:
                    correct += 1
                elif p in ob.stale_vals[bi]:
                    stale_hits += 1
                total += 1

            if run_evict and can_evict:
                logits_ev, diags_ev = model(
                    ob.x, n_frames=ob.n_frames, return_diagnostics=True, evict_gate_threshold=evict_tau
                )
                correct_ev += int((logits_ev.argmax(dim=-1) == ob.y).sum().item())
                shift = float((logits - logits_ev).abs().max(dim=-1).values.mean().item())
                logit_shifts.append(shift)
                assert diags_ev is not None
                ret_fracs_l0.append(float(diags_ev[0]["kv_retention_frac"].item()))
                if len(diags_ev) > 1 and "kv_retention_frac" in diags_ev[1]:
                    ret_fracs_l1.append(float(diags_ev[1]["kv_retention_frac"].item()))

        results[f"{tag}_acc"] = round(correct / total, 4)
        if q_split == "overwritten":
            results[f"{tag}_stale_err"] = round(stale_hits / total, 4)
        if run_evict and can_evict:
            acc_full = correct / total
            acc_ev = correct_ev / total
            results[f"{tag}_evict_acc"] = round(acc_ev, 4)
            results[f"{tag}_evict_acc_delta"] = round(abs(acc_full - acc_ev), 4)
            results[f"{tag}_evict_logit_shift"] = round(float(np.mean(logit_shifts)), 4)
            ret_mean = float(np.mean(ret_fracs_l0 + ret_fracs_l1)) if ret_fracs_l1 else float(np.mean(ret_fracs_l0))
            results[f"{tag}_kv_retention"] = round(ret_mean, 4)

    # 4. Clock compression diagnostic across F16 vs F107 skewed
    diag_rng = np.random.default_rng(7777)
    ob16 = generate_visual_kv_overwrite_batch(16, n_updates=4, n_frames=16, rng=diag_rng, n_queries=1, device=device)
    ob107 = generate_visual_skewed_dilution_batch(16, idle_dwell=100, rng=diag_rng, mode="hold_stale_overwrite", device=device)
    _, d16 = model(ob16.x, n_frames=16, return_diagnostics=True)
    _, d107 = model(ob107.x, n_frames=107, return_diagnostics=True)
    if d16 and "clock" in d16[0]:
        results["layer0_vis_clock_F16"] = round(float(d16[0]["clock"][:, :, 16 * PATCHES_PER_FRAME - 1].mean().item()), 2)
        results["layer0_vis_clock_skew107"] = round(float(d107[0]["clock"][:, :, 107 * PATCHES_PER_FRAME - 1].mean().item()), 2)

    return results


@torch.no_grad()
def evaluate_visual_bandpass_and_skewed(
    model: ToyMultimodalTransformer,
    arm: str,
    device: str,
    n_eval: int = 512,
    evict_tau: float = 0.05,
) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 64
    can_evict = arm in EVICTABLE_ARMS

    specs = [
        ("fixed1_interior", 10, True, None, (3, 4, 5, 6), False),
        ("id_F20_interior", 20, False, None, (3, 4, 5, 6), False),
        ("ood_F60_interior", 60, False, None, (3, 4, 5, 6), False),
        ("ood_F96_interior", 96, False, None, (3, 4, 5, 6), False),
        ("skewed_F100_interior", 100, False, 91, (3, 4, 5, 6), True),
    ]
    for tag, n_fr, fixed_dw, skew_dw, offsets, run_evict in specs:
        correct = 0
        correct_ev = 0
        logit_shifts: List[float] = []
        ret_fracs: List[float] = []
        total = 0
        for _ in range(n_eval // bs):
            bp = generate_visual_bandpass_batch(
                bs,
                n_frames=n_fr,
                rng=eval_rng,
                allowed_offsets=offsets,
                fixed_dwell=fixed_dw,
                skewed_idle_dwell=skew_dw,
                device=device,
            )
            logits, _ = model(bp.x, n_frames=bp.n_frames)
            correct += int((logits.argmax(dim=-1) == bp.y).sum().item())
            total += bs

            if run_evict and can_evict:
                logits_ev, diags_ev = model(
                    bp.x, n_frames=bp.n_frames, return_diagnostics=True, evict_gate_threshold=evict_tau
                )
                correct_ev += int((logits_ev.argmax(dim=-1) == bp.y).sum().item())
                logit_shifts.append(float((logits - logits_ev).abs().max(dim=-1).values.mean().item()))
                assert diags_ev is not None
                rets = [float(d["kv_retention_frac"].item()) for d in diags_ev if "kv_retention_frac" in d]
                ret_fracs.append(float(np.mean(rets)))

        results[tag] = round(correct / total, 4)
        if run_evict and can_evict:
            acc_full = correct / total
            acc_ev = correct_ev / total
            results[f"{tag}_evict_acc"] = round(acc_ev, 4)
            results[f"{tag}_evict_acc_delta"] = round(abs(acc_full - acc_ev), 4)
            results[f"{tag}_evict_logit_shift"] = round(float(np.mean(logit_shifts)), 4)
            results[f"{tag}_kv_retention"] = round(float(np.mean(ret_fracs)), 4)

    diag_rng = np.random.default_rng(7777)
    bp20 = generate_visual_bandpass_batch(16, n_frames=20, rng=diag_rng, device=device)
    bp100 = generate_visual_bandpass_batch(16, n_frames=100, rng=diag_rng, skewed_idle_dwell=91, device=device)
    _, d20 = model(bp20.x, n_frames=20, return_diagnostics=True)
    _, d100 = model(bp100.x, n_frames=100, return_diagnostics=True)
    if d20 and "clock" in d20[0]:
        results["layer0_vis_clock_F20"] = round(float(d20[0]["clock"][:, :, 20 * PATCHES_PER_FRAME - 1].mean().item()), 2)
        results["layer0_vis_clock_skew100"] = round(float(d100[0]["clock"][:, :, 100 * PATCHES_PER_FRAME - 1].mean().item()), 2)

    return results


def train_and_eval_job(job: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    bench = job["bench"]
    arm = job["arm"]
    seed = job["seed"]
    steps = job["steps"]
    batch_size = job["batch_size"]
    n_eval = job["n_eval"]
    device = job["device"]

    t0 = time.time()
    rng = set_seed(seed * 1000 + (0 if bench == "visual_kv_overwrite" else 500))

    if bench == "visual_kv_overwrite":
        vocab_size, n_classes = OVERWRITE_VOCAB, OVERWRITE_N_CLASSES
    elif bench == "visual_bandpass_offset":
        vocab_size, n_classes = BANDPASS_VOCAB, BANDPASS_N_CLASSES
    else:
        raise ValueError(f"Unknown bench {bench!r}")

    model = ToyMultimodalTransformer(vocab_size=vocab_size, n_classes=n_classes, arm=arm).to(device)
    n_params = model.count_parameters()

    lr_max = 4.0e-3
    lr_min = 4.0e-4
    warmup = max(40, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)

    s1 = int(round(500 * (steps / 1600)))
    s2 = int(round(900 * (steps / 1600)))
    bp_s1 = int(round(450 * (steps / 1600)))

    model.train()
    last_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if bench == "visual_kv_overwrite":
            if step <= s1:
                n_upd, n_fr = 0, 4
            elif step <= s2:
                n_upd = 2
                n_fr = int(rng.integers(6, 11))
            else:
                n_upd = 4
                n_fr = int(rng.integers(12, 21))
            ob = generate_visual_kv_overwrite_batch(
                batch_size, n_updates=n_upd, n_frames=n_fr, rng=rng, n_queries=4, device=device
            )
            logits, _ = model(ob.x, n_frames=ob.n_frames, query_positions=ob.q_positions)
            loss = F.cross_entropy(logits.reshape(-1, n_classes), ob.y.reshape(-1))
        else:
            if step <= bp_s1 or step % 5 == 0:
                fixed = True
                n_fr = 10
            else:
                fixed = False
                n_fr = int(rng.integers(14, 27))
            bp = generate_visual_bandpass_batch(
                batch_size,
                n_frames=n_fr,
                rng=rng,
                allowed_offsets=(1, 2, 3, 4, 5, 6),
                fixed_dwell=fixed,
                device=device,
            )
            logits, _ = model(bp.x, n_frames=bp.n_frames)
            loss = F.cross_entropy(logits, bp.y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

    if bench == "visual_kv_overwrite":
        metrics = evaluate_visual_kv_overwrite_and_skewed(model, arm=arm, device=device, n_eval=n_eval)
    else:
        metrics = evaluate_visual_bandpass_and_skewed(model, arm=arm, device=device, n_eval=n_eval)

    elapsed = round(time.time() - t0, 2)
    return {
        "bench": bench,
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "train_loss": round(last_loss, 4),
        "elapsed_s": elapsed,
        "metrics": metrics,
    }


def _agg(rows: List[Dict[str, Any]], key: str) -> Tuple[float, float]:
    vals = [r["metrics"][key] for r in rows]
    arr = np.array(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def write_summary_markdown(
    all_runs: List[Dict[str, Any]],
    arms: List[str],
    out_md: Path,
) -> str:
    by_ba: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in all_runs:
        by_ba.setdefault((r["bench"], r["arm"]), []).append(r)

    lines: List[str] = []
    lines.append("# Jacobian-Weighted Helical M-RoPE `2D+T` Local Kill-Gate Results (`JACOBIAN_MROPE_2DT_v1`)\n")

    # Table 1A: Balanced overwrite
    lines.append("## 1A. `visual_kv_overwrite` — Balanced ID & OOD (3-Seed Mean ± Std, `n_eval = 512`/split)\n")
    lines.append(
        "| Arm | Params | Spatial LastFrame | ID `F16` Over / Untouch | OOD `4×` `F64` Over / Untouch | OOD `8×` `F128` Over / Untouch | OOD `U=12` `F64` Over / Untouch | L0 Clock `F16→Skew107` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        rows = by_ba.get(("visual_kv_overwrite", arm), [])
        if not rows:
            continue
        p = rows[0]["params"]
        sp, sp_s = _agg(rows, "spatial_lastframe")
        i_ov, _ = _agg(rows, "id_F16_overwritten_acc")
        i_un, _ = _agg(rows, "id_F16_untouched_acc")
        o4_ov, _ = _agg(rows, "ood_fps4x_F64_overwritten_acc")
        o4_un, _ = _agg(rows, "ood_fps4x_F64_untouched_acc")
        o8_ov, _ = _agg(rows, "ood_fps8x_F128_overwritten_acc")
        o8_un, _ = _agg(rows, "ood_fps8x_F128_untouched_acc")
        u12_ov, _ = _agg(rows, "ood_updates12_F64_overwritten_acc")
        u12_un, _ = _agg(rows, "ood_updates12_F64_untouched_acc")
        c16, _ = _agg(rows, "layer0_vis_clock_F16")
        c107, _ = _agg(rows, "layer0_vis_clock_skew107")
        lines.append(
            f"| `{arm}` | `{p:,}` | `{sp:.3f}±{sp_s:.3f}` | `{i_ov:.3f} / {i_un:.3f}` | "
            f"`{o4_ov:.3f} / {o4_un:.3f}` | `{o8_ov:.3f} / {o8_un:.3f}` | "
            f"`{u12_ov:.3f} / {u12_un:.3f}` | `{c16:.1f} → {c107:.1f}` |"
        )
    lines.append("")

    # Table 1B: Zero-shot 100x / 200x Skewed-Dwell Softmax Dilution + Physical KV Eviction!
    lines.append("## 1B. Zero-Shot Extreme Skewed-Dwell Softmax Dilution (`100×` / `200×` Static Hold, NEVER Seen in Training)\n")
    lines.append(
        "| Arm | Stale-100× Overwrite (`Stale↓`) | Hold-Last-100× Over / Untouch | Hold-Last-200× Over / Untouch | Evict `τ=0.05` Stale-100× Acc (`ΔAcc` / `LogitShift↓` / `KV%`) | Evict `τ=0.05` Hold-100× Over Acc (`ΔAcc` / `LogitShift↓` / `KV%`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for arm in arms:
        rows = by_ba.get(("visual_kv_overwrite", arm), [])
        if not rows:
            continue
        st100, st100_s = _agg(rows, "skewed_stale_overwrite_100x_acc")
        st100_err, _ = _agg(rows, "skewed_stale_overwrite_100x_stale_err")
        hl100_o, _ = _agg(rows, "skewed_hold_last_100x_over_acc")
        hl100_u, _ = _agg(rows, "skewed_hold_last_100x_untouch_acc")
        hl200_o, _ = _agg(rows, "skewed_hold_last_200x_over_acc")
        hl200_u, _ = _agg(rows, "skewed_hold_last_200x_untouch_acc")

        if "skewed_stale_overwrite_100x_evict_acc" in rows[0]["metrics"]:
            es_acc, _ = _agg(rows, "skewed_stale_overwrite_100x_evict_acc")
            es_da, _ = _agg(rows, "skewed_stale_overwrite_100x_evict_acc_delta")
            es_ls, _ = _agg(rows, "skewed_stale_overwrite_100x_evict_logit_shift")
            es_kv, _ = _agg(rows, "skewed_stale_overwrite_100x_kv_retention")
            ev_s_str = f"`{es_acc:.3f}` (`{es_da:.3f}` / `{es_ls:.3f}` / `{100*es_kv:.1f}%`)"

            eh_acc, _ = _agg(rows, "skewed_hold_last_100x_over_evict_acc")
            eh_da, _ = _agg(rows, "skewed_hold_last_100x_over_evict_acc_delta")
            eh_ls, _ = _agg(rows, "skewed_hold_last_100x_over_evict_logit_shift")
            eh_kv, _ = _agg(rows, "skewed_hold_last_100x_over_kv_retention")
            ev_h_str = f"`{eh_acc:.3f}` (`{eh_da:.3f}` / `{eh_ls:.3f}` / `{100*eh_kv:.1f}%`)"
        else:
            ev_s_str = "—"
            ev_h_str = "—"

        lines.append(
            f"| `{arm}` | `{st100:.3f}±{st100_s:.3f}` (`{st100_err:.3f}`) | `{hl100_o:.3f} / {hl100_u:.3f}` | "
            f"`{hl200_o:.3f} / {hl200_u:.3f}` | {ev_s_str} | {ev_h_str} |"
        )
    lines.append("")

    # Table 2: Bandpass + Skewed Bandpass + Eviction
    lines.append("## 2. `visual_bandpass_offset` — 2,400 Steps + Zero-Shot Skewed-F100 + Eviction (`k ∈ {3,4,5,6}`)\n")
    lines.append(
        "| Arm | Fixed1 (`F10`) | ID `F20` | OOD `F60` | OOD `F96` | Zero-Shot Skewed `F100` (Dense) | Evict `τ=0.05` Skewed `F100` (`ΔAcc` / `LogitShift↓` / `KV%`) | L0 Clock `F20→Skew100` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        rows = by_ba.get(("visual_bandpass_offset", arm), [])
        if not rows:
            continue
        fx, fx_s = _agg(rows, "fixed1_interior")
        i20, i20_s = _agg(rows, "id_F20_interior")
        o60, o60_s = _agg(rows, "ood_F60_interior")
        o96, o96_s = _agg(rows, "ood_F96_interior")
        sk100, sk100_s = _agg(rows, "skewed_F100_interior")
        c20, _ = _agg(rows, "layer0_vis_clock_F20")
        c100, _ = _agg(rows, "layer0_vis_clock_skew100")
        if "skewed_F100_interior_evict_acc" in rows[0]["metrics"]:
            ea, _ = _agg(rows, "skewed_F100_interior_evict_acc")
            eda, _ = _agg(rows, "skewed_F100_interior_evict_acc_delta")
            els, _ = _agg(rows, "skewed_F100_interior_evict_logit_shift")
            ekv, _ = _agg(rows, "skewed_F100_interior_kv_retention")
            ev_str = f"`{ea:.3f}` (`{eda:.3f}` / `{els:.3f}` / `{100*ekv:.1f}%`)"
        else:
            ev_str = "—"
        lines.append(
            f"| `{arm}` | `{fx:.3f}±{fx_s:.3f}` | `{i20:.3f}±{i20_s:.3f}` | `{o60:.3f}±{o60_s:.3f}` | "
            f"`{o96:.3f}±{o96_s:.3f}` | `{sk100:.3f}±{sk100_s:.3f}` | {ev_str} | `{c20:.1f} → {c100:.1f}` |"
        )
    lines.append("")

    # Pre-registered Gate Verdicts (JG1-JG4)
    lines.append("## 3. Pre-Registered Kill-Gate Verdicts (`JG1`–`JG4`)\n")
    jqk = "jacobian_helical_frame_qk"
    jts = "jacobian_helical_frame_tslicev"
    nqk = "helical_mrope_frame_qk"
    if ("visual_kv_overwrite", jqk) in by_ba and ("visual_kv_overwrite", nqk) in by_ba:
        r_j = by_ba[("visual_kv_overwrite", jqk)]
        r_n = by_ba[("visual_kv_overwrite", nqk)]

        # JG1
        sp_j = _agg(r_j, "spatial_lastframe")[0]
        id_j = 0.5 * (_agg(r_j, "id_F16_overwritten_acc")[0] + _agg(r_j, "id_F16_untouched_acc")[0])
        f64_j = 0.5 * (_agg(r_j, "ood_fps4x_F64_overwritten_acc")[0] + _agg(r_j, "ood_fps4x_F64_untouched_acc")[0])
        f64_n = 0.5 * (_agg(r_n, "ood_fps4x_F64_overwritten_acc")[0] + _agg(r_n, "ood_fps4x_F64_untouched_acc")[0])
        jg1 = (sp_j >= 0.990) and (id_j >= 0.980) and (f64_j >= 0.950) and (f64_j >= f64_n - 0.020)
        lines.append(
            f"- **JG1 (No Regression on Balanced Overwrite & Spatial Integrity):** **{'PASS' if jg1 else 'FAIL'}** — "
            f"`{jqk}` spatial=`{sp_j:.3f}`, ID=`{id_j:.3f}`, `F64`=`{f64_j:.3f}` vs `{nqk}` `F64`=`{f64_n:.3f}`."
        )

        # JG2
        st_j = _agg(r_j, "skewed_stale_overwrite_100x_acc")[0]
        st_n = _agg(r_n, "skewed_stale_overwrite_100x_acc")[0]
        hl100_j = 0.5 * (_agg(r_j, "skewed_hold_last_100x_over_acc")[0] + _agg(r_j, "skewed_hold_last_100x_untouch_acc")[0])
        hl100_n = 0.5 * (_agg(r_n, "skewed_hold_last_100x_over_acc")[0] + _agg(r_n, "skewed_hold_last_100x_untouch_acc")[0])
        hl200_j = 0.5 * (_agg(r_j, "skewed_hold_last_200x_over_acc")[0] + _agg(r_j, "skewed_hold_last_200x_untouch_acc")[0])
        hl200_n = 0.5 * (_agg(r_n, "skewed_hold_last_200x_over_acc")[0] + _agg(r_n, "skewed_hold_last_200x_untouch_acc")[0])
        non_hel = [a for a in ("standard_mrope", "videorope_lowfreq", "hope_hybrid_t", "temporal_fox") if ("visual_kv_overwrite", a) in by_ba]
        best_base_st = max(_agg(by_ba[("visual_kv_overwrite", a)], "skewed_stale_overwrite_100x_acc")[0] for a in non_hel)
        best_base_hl = max(
            0.5 * (_agg(by_ba[("visual_kv_overwrite", a)], "skewed_hold_last_100x_over_acc")[0] + _agg(by_ba[("visual_kv_overwrite", a)], "skewed_hold_last_100x_untouch_acc")[0])
            for a in non_hel
        )
        beat_naive = (st_j - st_n >= 0.150) or ((st_j - st_n >= 0.100) and (hl200_j - hl200_n >= 0.100))
        jg2 = (st_j >= 0.850) and (hl100_j >= 0.850) and (st_j - best_base_st >= 0.200) and (hl100_j - best_base_hl >= 0.200) and beat_naive
        lines.append(
            f"- **JG2 (Zero-Shot `100×` Skewed-Dwell Softmax Dilution vs Naive `β=0`):** **{'PASS' if jg2 else 'FAIL'}** — "
            f"Stale-100× `{jqk}`=`{st_j:.3f}` vs Naive `{nqk}`=`{st_n:.3f}` (`Δ={st_j - st_n:+.3f}`) vs best baseline=`{best_base_st:.3f}`; "
            f"Hold-100× `{hl100_j:.3f}` vs Naive `{hl100_n:.3f}` vs best baseline=`{best_base_hl:.3f}`; "
            f"Hold-200× `{hl200_j:.3f}` vs Naive `{hl200_n:.3f}` (`Δ={hl200_j - hl200_n:+.3f}`)."
        )

        # JG3
        kv_st_j = _agg(r_j, "skewed_stale_overwrite_100x_kv_retention")[0]
        da_st_j = _agg(r_j, "skewed_stale_overwrite_100x_evict_acc_delta")[0]
        ls_st_j = _agg(r_j, "skewed_stale_overwrite_100x_evict_logit_shift")[0]
        ls_st_n = _agg(r_n, "skewed_stale_overwrite_100x_evict_logit_shift")[0]
        kv_hl_j = _agg(r_j, "skewed_hold_last_100x_over_kv_retention")[0]
        da_hl_j = _agg(r_j, "skewed_hold_last_100x_over_evict_acc_delta")[0]
        ls_hl_j = _agg(r_j, "skewed_hold_last_100x_over_evict_logit_shift")[0]
        ls_hl_n = _agg(r_n, "skewed_hold_last_100x_over_evict_logit_shift")[0]
        ratio_st = ls_st_n / max(ls_st_j, 1e-6)
        ratio_hl = ls_hl_n / max(ls_hl_j, 1e-6)
        jg3 = (
            (kv_st_j <= 0.25) and (kv_hl_j <= 0.25)
            and (da_st_j <= 0.020) and (da_hl_j <= 0.020)
            and (ratio_st >= 5.0 or ratio_hl >= 5.0)
        )
        lines.append(
            f"- **JG3 (Bounded-Error Whole-Frame KV Eviction `τ=0.05`):** **{'PASS' if jg3 else 'FAIL'}** — "
            f"Stale-100× KV=`{100*kv_st_j:.1f}%`, ΔAcc=`{da_st_j:.4f}`, LogitShift `{ls_st_j:.4f}` vs Naive `{ls_st_n:.4f}` (`{ratio_st:.1f}×` lower); "
            f"Hold-100× KV=`{100*kv_hl_j:.1f}%`, ΔAcc=`{da_hl_j:.4f}`, LogitShift `{ls_hl_j:.4f}` vs Naive `{ls_hl_n:.4f}` (`{ratio_hl:.1f}×` lower)."
        )

    if ("visual_bandpass_offset", jts) in by_ba and ("visual_bandpass_offset", nqk) in by_ba:
        bp_cand = jts if _agg(by_ba[("visual_bandpass_offset", jts)], "ood_F60_interior")[0] >= _agg(by_ba[("visual_bandpass_offset", jqk)], "ood_F60_interior")[0] else jqk
        r_bp_j = by_ba[("visual_bandpass_offset", bp_cand)]
        r_bp_n = by_ba[("visual_bandpass_offset", nqk)]
        f60_j = _agg(r_bp_j, "ood_F60_interior")[0]
        sk_j = _agg(r_bp_j, "skewed_F100_interior")[0]
        sk_n = _agg(r_bp_n, "skewed_F100_interior")[0]
        sk_ev_j = _agg(r_bp_j, "skewed_F100_interior_evict_acc")[0]
        sk_kv_j = _agg(r_bp_j, "skewed_F100_interior_kv_retention")[0]
        sk_ls_j = _agg(r_bp_j, "skewed_F100_interior_evict_logit_shift")[0]
        sk_ls_n = _agg(r_bp_n, "skewed_F100_interior_evict_logit_shift")[0]
        bp_ratio = sk_ls_n / max(sk_ls_j, 1e-6)
        non_hel_bp = [a for a in ("standard_mrope", "videorope_lowfreq", "hope_hybrid_t", "temporal_fox") if ("visual_bandpass_offset", a) in by_ba]
        best_base_f60 = max(_agg(by_ba[("visual_bandpass_offset", a)], "ood_F60_interior")[0] for a in non_hel_bp)
        jg4 = (
            (f60_j >= 0.850) and (f60_j - best_base_f60 >= 0.350)
            and (sk_j >= 0.850) and (sk_ev_j >= 0.850) and (sk_kv_j <= 0.25)
            and ((bp_ratio >= 3.0) or (sk_j - sk_n >= 0.100))
        )
        lines.append(
            f"- **JG4 (Bandpass Event-Offset & Skewed-F100):** **{'PASS' if jg4 else 'FAIL'}** — "
            f"`{bp_cand}` `F60`=`{f60_j:.3f}` vs best baseline=`{best_base_f60:.3f}` (`Δ={f60_j - best_base_f60:+.3f}`); "
            f"Skewed-F100 dense=`{sk_j:.3f}` (Naive=`{sk_n:.3f}`), evict=`{sk_ev_j:.3f}` (KV=`{100*sk_kv_j:.1f}%`), "
            f"LogitShift `{sk_ls_j:.4f}` vs Naive `{sk_ls_n:.4f}` (`{bp_ratio:.1f}×` lower)."
        )

    md_text = "\n".join(lines) + "\n"
    out_md.write_text(md_text)
    return md_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(JACOBIAN_KILLGATE_ARMS))
    parser.add_argument("--benches", nargs="+", default=["visual_kv_overwrite", "visual_bandpass_offset"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--ow-steps", type=int, default=1600)
    parser.add_argument("--bp-steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=512)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Dict[str, Any]] = []
    for bench in args.benches:
        steps = args.ow_steps if bench == "visual_kv_overwrite" else args.bp_steps
        for arm in args.arms:
            for seed in args.seeds:
                jobs.append(
                    {
                        "bench": bench,
                        "arm": arm,
                        "seed": seed,
                        "steps": steps,
                        "batch_size": args.batch_size,
                        "n_eval": args.n_eval,
                        "device": args.device,
                    }
                )

    print(
        f"Launching {len(jobs)} jobs across {args.workers} workers "
        f"(ow_steps={args.ow_steps}, bp_steps={args.bp_steps}, bs={args.batch_size})...",
        flush=True,
    )
    t_start = time.time()
    all_runs: List[Dict[str, Any]] = []

    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        fut_map = {ex.submit(train_and_eval_job, j): j for j in jobs}
        done = 0
        for fut in cf.as_completed(fut_map):
            res = fut.result()
            all_runs.append(res)
            done += 1
            m = res["metrics"]
            if res["bench"] == "visual_kv_overwrite":
                ev_part = (
                    f" ev={m['skewed_stale_overwrite_100x_evict_acc']:.3f}(ls={m['skewed_stale_overwrite_100x_evict_logit_shift']:.2f},kv={100*m['skewed_stale_overwrite_100x_kv_retention']:.0f}%)"
                    if "skewed_stale_overwrite_100x_evict_acc" in m
                    else ""
                )
                brief = (
                    f"F64={m['ood_fps4x_F64_overwritten_acc']:.3f}/{m['ood_fps4x_F64_untouched_acc']:.3f} "
                    f"Stale100x={m['skewed_stale_overwrite_100x_acc']:.3f} "
                    f"Hold100x={m['skewed_hold_last_100x_over_acc']:.3f}/{m['skewed_hold_last_100x_untouch_acc']:.3f}{ev_part}"
                )
            else:
                ev_part = (
                    f" ev={m['skewed_F100_interior_evict_acc']:.3f}(ls={m['skewed_F100_interior_evict_logit_shift']:.2f},kv={100*m['skewed_F100_interior_kv_retention']:.0f}%)"
                    if "skewed_F100_interior_evict_acc" in m
                    else ""
                )
                brief = (
                    f"fx1={m['fixed1_interior']:.3f} F60={m['ood_F60_interior']:.3f} "
                    f"Skew100={m['skewed_F100_interior']:.3f}{ev_part}"
                )
            print(
                f"[{done:02d}/{len(jobs)}] {res['bench']:22s} {res['arm']:30s} s{res['seed']} "
                f"loss={res['train_loss']:.3f} ({res['elapsed_s']:5.1f}s) | {brief}",
                flush=True,
            )

    all_runs.sort(key=lambda r: (r["bench"], args.arms.index(r["arm"]), r["seed"]))
    total_s = round(time.time() - t_start, 1)

    out_json = out_dir / "jacobian_2dt_killgate.json"
    out_json.write_text(json.dumps({"total_elapsed_s": total_s, "runs": all_runs}, indent=2))
    md_text = write_summary_markdown(all_runs, args.arms, out_dir / "jacobian_2dt_killgate.md")
    print(f"\nDone in {total_s}s. Saved {out_json} and {out_dir / 'jacobian_2dt_killgate.md'}\n", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
