"""Parallel local Apple M1 runner for the pre-registered 2D+T Helical M-RoPE kill-gate."""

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
    ALL_ARMS,
    BANDPASS_N_CLASSES,
    BANDPASS_VOCAB,
    GRID_H,
    GRID_W,
    OVERWRITE_N_CLASSES,
    OVERWRITE_VOCAB,
    ToyMultimodalTransformer,
    generate_visual_bandpass_batch,
    generate_visual_kv_overwrite_batch,
)

PATCHES_PER_FRAME = GRID_H * GRID_W


def set_seed(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


@torch.no_grad()
def evaluate_visual_kv_overwrite(
    model: ToyMultimodalTransformer,
    device: str,
    n_eval: int = 512,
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
        preds = logits.argmax(dim=-1)
        correct += int((preds == ob.y).sum().item())
        total += bs
    results["spatial_lastframe"] = round(correct / total, 4)

    # 2. ID + OOD variable-FPS + OOD high-update overwrite & untouched splits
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

    # 3. Clock compression diagnostic: total ticks across 64 frames (8 events) vs 16 frames (8 events)
    diag_rng = np.random.default_rng(7777)
    ob16 = generate_visual_kv_overwrite_batch(16, n_updates=4, n_frames=16, rng=diag_rng, n_queries=1, device=device)
    ob64 = generate_visual_kv_overwrite_batch(16, n_updates=4, n_frames=64, rng=diag_rng, n_queries=1, device=device)
    _, d16 = model(ob16.x, n_frames=16, return_diagnostics=True)
    _, d64 = model(ob64.x, n_frames=64, return_diagnostics=True)
    if d16 and "clock" in d16[0]:
        # Last visual token clock (just before query tail)
        results["layer0_vis_clock_F16"] = round(float(d16[0]["clock"][:, :, 16 * PATCHES_PER_FRAME - 1].mean().item()), 2)
        results["layer0_vis_clock_F64"] = round(float(d64[0]["clock"][:, :, 64 * PATCHES_PER_FRAME - 1].mean().item()), 2)

    return results


@torch.no_grad()
def evaluate_visual_bandpass(
    model: ToyMultimodalTransformer,
    device: str,
    n_eval: int = 512,
) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 64

    specs = [
        ("fixed1_interior", 10, True, (3, 4, 5, 6)),
        ("id_F20_all", 20, False, (1, 2, 3, 4, 5, 6)),
        ("id_F20_interior", 20, False, (3, 4, 5, 6)),
        ("ood_F60_interior", 60, False, (3, 4, 5, 6)),
        ("ood_F96_interior", 96, False, (3, 4, 5, 6)),
    ]
    for tag, n_fr, fixed_dw, offsets in specs:
        correct = 0
        total = 0
        for _ in range(n_eval // bs):
            bp = generate_visual_bandpass_batch(
                bs, n_frames=n_fr, rng=eval_rng, allowed_offsets=offsets, fixed_dwell=fixed_dw, device=device
            )
            logits, _ = model(bp.x, n_frames=bp.n_frames)
            preds = logits.argmax(dim=-1)
            correct += int((preds == bp.y).sum().item())
            total += bs
        results[tag] = round(correct / total, 4)

    # Clock compression diagnostic across 20 vs 60 frames (both 10 events)
    diag_rng = np.random.default_rng(7777)
    bp20 = generate_visual_bandpass_batch(16, n_frames=20, rng=diag_rng, device=device)
    bp60 = generate_visual_bandpass_batch(16, n_frames=60, rng=diag_rng, device=device)
    _, d20 = model(bp20.x, n_frames=20, return_diagnostics=True)
    _, d60 = model(bp60.x, n_frames=60, return_diagnostics=True)
    if d20 and "clock" in d20[0]:
        results["layer0_vis_clock_F20"] = round(float(d20[0]["clock"][:, :, 20 * PATCHES_PER_FRAME - 1].mean().item()), 2)
        results["layer0_vis_clock_F60"] = round(float(d60[0]["clock"][:, :, 60 * PATCHES_PER_FRAME - 1].mean().item()), 2)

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
                n_fr = int(rng.integers(6, 11))  # [6, 10]
            else:
                n_upd = 4
                n_fr = int(rng.integers(12, 21))  # [12, 20], mean 16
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
                n_fr = int(rng.integers(14, 27))  # [14, 26], mean 20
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
        metrics = evaluate_visual_kv_overwrite(model, device=device, n_eval=n_eval)
    else:
        metrics = evaluate_visual_bandpass(model, device=device, n_eval=n_eval)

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


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def write_summary_markdown(
    all_runs: List[Dict[str, Any]],
    arms: List[str],
    out_md: Path,
) -> str:
    by_ba: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in all_runs:
        by_ba.setdefault((r["bench"], r["arm"]), []).append(r)

    lines: List[str] = []
    lines.append("# Helical M-RoPE `2D+T` Local M1 Kill-Gate Results (`HELICAL_MROPE_2DT_v2`)\n")

    # Benchmark 1 table
    lines.append("## 1. `visual_kv_overwrite` (3-Seed Mean ± Std, `n_eval = 512`/split)\n")
    lines.append(
        "| Arm | Params | Spatial LastFrame | ID `F16` Over / Untouch | OOD `4×` `F64` Over / Untouch (Stale ↓) | OOD `8×` `F128` Over / Untouch | OOD `U=12` `F64` Over / Untouch | L0 Clock `F16→F64` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        rows = by_ba.get(("visual_kv_overwrite", arm), [])
        if not rows:
            continue
        p = rows[0]["params"]
        sp = _fmt(*_agg(rows, "spatial_lastframe"))
        id_ov, _ = _agg(rows, "id_F16_overwritten_acc")
        id_un, _ = _agg(rows, "id_F16_untouched_acc")
        o4_ov, o4_ov_s = _agg(rows, "ood_fps4x_F64_overwritten_acc")
        o4_un, o4_un_s = _agg(rows, "ood_fps4x_F64_untouched_acc")
        o4_st, _ = _agg(rows, "ood_fps4x_F64_stale_err")
        o8_ov, _ = _agg(rows, "ood_fps8x_F128_overwritten_acc")
        o8_un, _ = _agg(rows, "ood_fps8x_F128_untouched_acc")
        u12_ov, _ = _agg(rows, "ood_updates12_F64_overwritten_acc")
        u12_un, _ = _agg(rows, "ood_updates12_F64_untouched_acc")
        c16, _ = _agg(rows, "layer0_vis_clock_F16")
        c64, _ = _agg(rows, "layer0_vis_clock_F64")
        lines.append(
            f"| `{arm}` | `{p:,}` | `{sp}` | `{id_ov:.3f} / {id_un:.3f}` | "
            f"`{o4_ov:.3f}±{o4_ov_s:.3f} / {o4_un:.3f}±{o4_un_s:.3f}` (`{o4_st:.3f}`) | "
            f"`{o8_ov:.3f} / {o8_un:.3f}` | `{u12_ov:.3f} / {u12_un:.3f}` | `{c16:.1f} → {c64:.1f}` |"
        )
    lines.append("")

    # Benchmark 2 table
    lines.append("## 2. `visual_bandpass_offset` (3-Seed Mean ± Std, Interior `k ∈ {3,4,5,6}`, `n_eval = 512`)\n")
    lines.append(
        "| Arm | Params | Fixed Dwell=1 (`F10`) | ID `F20` Interior | OOD `3×` `F60` Interior | OOD `4.8×` `F96` Interior | L0 Clock `F20→F60` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        rows = by_ba.get(("visual_bandpass_offset", arm), [])
        if not rows:
            continue
        p = rows[0]["params"]
        fx = _fmt(*_agg(rows, "fixed1_interior"))
        i20 = _fmt(*_agg(rows, "id_F20_interior"))
        o60 = _fmt(*_agg(rows, "ood_F60_interior"))
        o96 = _fmt(*_agg(rows, "ood_F96_interior"))
        c20, _ = _agg(rows, "layer0_vis_clock_F20")
        c60, _ = _agg(rows, "layer0_vis_clock_F60")
        lines.append(f"| `{arm}` | `{p:,}` | `{fx}` | `{i20}` | `{o60}` | `{o96}` | `{c20:.1f} → {c60:.1f}` |")
    lines.append("")

    # Gate evaluation
    lines.append("## 3. Pre-Registered Kill-Gate Verdicts (`G1`–`G4`)\n")
    can = "helical_mrope_frame_fullv"
    if ("visual_kv_overwrite", can) in by_ba and ("visual_bandpass_offset", can) in by_ba:
        ov_can = by_ba[("visual_kv_overwrite", can)]
        bp_can = by_ba[("visual_bandpass_offset", can)]

        sp_can, _ = _agg(ov_can, "spatial_lastframe")
        id_can = 0.5 * (_agg(ov_can, "id_F16_overwritten_acc")[0] + _agg(ov_can, "id_F16_untouched_acc")[0])
        if ("visual_kv_overwrite", "helical_gate_thw") in by_ba:
            ov_thw = by_ba[("visual_kv_overwrite", "helical_gate_thw")]
            sp_thw, _ = _agg(ov_thw, "spatial_lastframe")
            id_thw = 0.5 * (_agg(ov_thw, "id_F16_overwritten_acc")[0] + _agg(ov_thw, "id_F16_untouched_acc")[0])
            g1_pass = (sp_can >= 0.97) and ((sp_can - sp_thw >= 0.10) or (id_can - id_thw >= 0.10))
            lines.append(
                f"- **G1 (Spatial Integrity & `(H,W)` Must Stay Deterministic):** **{'PASS' if g1_pass else 'FAIL'}** — "
                f"`frame_fullv` spatial=`{sp_can:.3f}`, ID=`{id_can:.3f}` vs. `helical_gate_thw` spatial=`{sp_thw:.3f}`, ID=`{id_thw:.3f}` "
                f"(Δspatial=`{sp_can - sp_thw:+.3f}`, ΔID=`{id_can - id_thw:+.3f}`)."
            )

        o4_can = 0.5 * (
            _agg(ov_can, "ood_fps4x_F64_overwritten_acc")[0] + _agg(ov_can, "ood_fps4x_F64_untouched_acc")[0]
        )
        o4_can_un, _ = _agg(ov_can, "ood_fps4x_F64_untouched_acc")
        u12_can_ov, _ = _agg(ov_can, "ood_updates12_F64_overwritten_acc")
        det_arms = [a for a in ("standard_mrope", "videorope_lowfreq", "hope_hybrid_t") if ("visual_kv_overwrite", a) in by_ba]
        det_scores = {
            a: 0.5 * (
                _agg(by_ba[("visual_kv_overwrite", a)], "ood_fps4x_F64_overwritten_acc")[0]
                + _agg(by_ba[("visual_kv_overwrite", a)], "ood_fps4x_F64_untouched_acc")[0]
            )
            for a in det_arms
        }
        best_det_arm, best_det_val = max(det_scores.items(), key=lambda kv: kv[1])
        fox_ok = True
        fox_str = ""
        if ("visual_kv_overwrite", "temporal_fox") in by_ba:
            ov_fox = by_ba[("visual_kv_overwrite", "temporal_fox")]
            o4_fox_un, _ = _agg(ov_fox, "ood_fps4x_F64_untouched_acc")
            u12_fox_ov, _ = _agg(ov_fox, "ood_updates12_F64_overwritten_acc")
            fox_ok = (o4_can_un > o4_fox_un) or (u12_can_ov > u12_fox_ov)
            fox_str = f"; vs `temporal_fox` F64 untouched `{o4_can_un:.3f}` vs `{o4_fox_un:.3f}`, U12 over `{u12_can_ov:.3f}` vs `{u12_fox_ov:.3f}`"
        g2_pass = (o4_can >= 0.85) and (o4_can - best_det_val >= 0.20) and fox_ok
        lines.append(
            f"- **G2 (OOD `4×` FPS Visual Overwrite + Untouched):** **{'PASS' if g2_pass else 'FAIL'}** — "
            f"`frame_fullv` mean=`{o4_can:.3f}` vs best deterministic `{best_det_arm}`=`{best_det_val:.3f}` "
            f"(Δ=`{o4_can - best_det_val:+.3f}`){fox_str}."
        )

        bp60_can, _ = _agg(bp_can, "ood_F60_interior")
        comp_bp = [
            a
            for a in ("standard_mrope", "videorope_lowfreq", "hope_hybrid_t", "temporal_fox")
            if ("visual_bandpass_offset", a) in by_ba
        ]
        bp_scores = {a: _agg(by_ba[("visual_bandpass_offset", a)], "ood_F60_interior")[0] for a in comp_bp}
        best_bp_arm, best_bp_val = max(bp_scores.items(), key=lambda kv: kv[1])
        g3_pass = (bp60_can >= 0.80) and (bp60_can - best_bp_val >= 0.35)
        lines.append(
            f"- **G3 (OOD Visual Bandpass Event-Offset `F60` Interior):** **{'PASS' if g3_pass else 'FAIL'}** — "
            f"`frame_fullv`=`{bp60_can:.3f}` vs best baseline `{best_bp_arm}`=`{best_bp_val:.3f}` "
            f"(Δ=`{bp60_can - best_bp_val:+.3f}`)."
        )

        # G4 ablation comparisons
        g4_parts = []
        for ab_arm in ("helical_mrope_slot_fullv", "helical_mrope_frame_tslicev", "helical_mrope_frame_qk"):
            if ("visual_kv_overwrite", ab_arm) in by_ba and ("visual_bandpass_offset", ab_arm) in by_ba:
                ab_o4 = 0.5 * (
                    _agg(by_ba[("visual_kv_overwrite", ab_arm)], "ood_fps4x_F64_overwritten_acc")[0]
                    + _agg(by_ba[("visual_kv_overwrite", ab_arm)], "ood_fps4x_F64_untouched_acc")[0]
                )
                ab_bp60, _ = _agg(by_ba[("visual_bandpass_offset", ab_arm)], "ood_F60_interior")
                g4_parts.append(f"`{ab_arm}` (`F64`={ab_o4:.3f}, `BP60`={ab_bp60:.3f})")
        lines.append(
            f"- **G4 (Ablations vs `frame_fullv` `F64`={o4_can:.3f}, `BP60`={bp60_can:.3f}):** " + "; ".join(g4_parts) + "."
        )

    md_text = "\n".join(lines) + "\n"
    out_md.write_text(md_text)
    return md_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    parser.add_argument("--benches", nargs="+", default=["visual_kv_overwrite", "visual_bandpass_offset"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1600)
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
        for arm in args.arms:
            for seed in args.seeds:
                jobs.append(
                    {
                        "bench": bench,
                        "arm": arm,
                        "seed": seed,
                        "steps": args.steps,
                        "batch_size": args.batch_size,
                        "n_eval": args.n_eval,
                        "device": args.device,
                    }
                )

    print(f"Launching {len(jobs)} jobs across {args.workers} workers (steps={args.steps}, bs={args.batch_size})...", flush=True)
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
                brief = (
                    f"sp={m['spatial_lastframe']:.3f} "
                    f"F16={m['id_F16_overwritten_acc']:.3f}/{m['id_F16_untouched_acc']:.3f} "
                    f"F64={m['ood_fps4x_F64_overwritten_acc']:.3f}/{m['ood_fps4x_F64_untouched_acc']:.3f}"
                )
            else:
                brief = (
                    f"fx1={m['fixed1_interior']:.3f} "
                    f"F20={m['id_F20_interior']:.3f} "
                    f"F60={m['ood_F60_interior']:.3f} "
                    f"F96={m['ood_F96_interior']:.3f}"
                )
            print(
                f"[{done:02d}/{len(jobs)}] {res['bench']:22s} {res['arm']:28s} s{res['seed']} "
                f"loss={res['train_loss']:.3f} ({res['elapsed_s']:5.1f}s) | {brief}",
                flush=True,
            )

    all_runs.sort(key=lambda r: (r["bench"], args.arms.index(r["arm"]), r["seed"]))
    total_s = round(time.time() - t_start, 1)

    out_json = out_dir / "killgate_2dt_results.json"
    out_json.write_text(json.dumps({"total_elapsed_s": total_s, "runs": all_runs}, indent=2))
    md_text = write_summary_markdown(all_runs, args.arms, out_dir / "killgate_2dt_summary.md")
    print(f"\nDone in {total_s}s. Saved {out_json} and {out_dir / 'killgate_2dt_summary.md'}\n", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
