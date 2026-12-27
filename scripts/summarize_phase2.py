"""Summarize Phase 2 (Stages 8A, 8B, 8C) + Stage 4B/6 3-seed CIs into clean verification tables."""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path


def summarize() -> None:
    res = Path("results")
    s8a_p = res / "stage8a_droid_4m_diag.json"
    s8b_p = res / "stage8b_v2_action_cond_82m.json"
    if not s8b_p.exists():
        s8b_p = res / "stage8b_action_cond_82m.json"
    s8c_p = res / "stage8c_82m_multiseed.json"
    s4b_p = res / "stage4b_82m_droid.json"
    s6_p = res / "stage6_patch1_82m_2tier.json"

    if s8a_p.exists():
        d8a = json.loads(s8a_p.read_text())
        print(
            f"=== Stage 8A === frames={d8a['total_frames']:,} eps={d8a['n_episodes']:,} "
            f"(val_160+={d8a['n_val_eps_160plus']:,}) mean_r={d8a['mean_r_dq_pixel_l1']:.4f} "
            f"PASS={d8a['GATE_8A_PASS']} cost=${d8a['est_cost_usd']}"
        )

    if s8c_p.exists() and s4b_p.exists() and s6_p.exists():
        s4b = json.loads(s4b_p.read_text())["arms"]
        s6 = json.loads(s6_p.read_text())["standard_mrope_2tier_w4"]
        s8c = json.loads(s8c_p.read_text())
        print(f"\n=== Stage 8C (82M Unconditional 3-Seed Closure, cost=${s8c['total_est_cost_usd']}) ===")
        by_arm = {
            "standard_mrope_w2ruler": {
                42: (s4b["standard_mrope_w2ruler"]["id24"]["ov"], s4b["standard_mrope_w2ruler"]["fps3x_72f"]["ov"], s4b["standard_mrope_w2ruler"]["fps3x_72f"]["ch"], s4b["standard_mrope_w2ruler"]["long144f"]["b96_143"]["ov"], s4b["standard_mrope_w2ruler"]["long144f"]["b96_143"]["ch"], s4b["standard_mrope_w2ruler"]["long144f"]["mid_re"], s4b["standard_mrope_w2ruler"]["pause64"]["f76_ch"], s4b["standard_mrope_w2ruler"]["pause64"]["dall"])
            },
            "standard_mrope_2tier_w4": {
                42: (s6["id24"]["ov"], s6["fps3x_72f"]["ov"], s6["fps3x_72f"]["ch"], s6["long144f"]["b96_143"]["ov"], s6["long144f"]["b96_143"]["ch"], s6["long144f"]["mid_re"], s6["pause64"]["f76_ch"], s6["pause64"]["dall"])
            },
            "hope_hybrid_t_w2ruler": {
                42: (s4b["hope_hybrid_t_w2ruler"]["id24"]["ov"], s4b["hope_hybrid_t_w2ruler"]["fps3x_72f"]["ov"], s4b["hope_hybrid_t_w2ruler"]["fps3x_72f"]["ch"], s4b["hope_hybrid_t_w2ruler"]["long144f"]["b96_143"]["ov"], s4b["hope_hybrid_t_w2ruler"]["long144f"]["b96_143"]["ch"], s4b["hope_hybrid_t_w2ruler"]["long144f"]["mid_re"], s4b["hope_hybrid_t_w2ruler"]["pause64"]["f76_ch"], s4b["hope_hybrid_t_w2ruler"]["pause64"]["dall"])
            },
            "videorope_lowfreq_w2ruler": {},
            "naive_helical_mean_rot": {
                42: (s4b["naive_helical_mean_rot"]["id24"]["ov"], s4b["naive_helical_mean_rot"]["fps3x_72f"]["ov"], s4b["naive_helical_mean_rot"]["fps3x_72f"]["ch"], s4b["naive_helical_mean_rot"]["long144f"]["b96_143"]["ov"], s4b["naive_helical_mean_rot"]["long144f"]["b96_143"]["ch"], s4b["naive_helical_mean_rot"]["long144f"]["mid_re"], s4b["naive_helical_mean_rot"]["pause64"]["f76_ch"], s4b["naive_helical_mean_rot"]["pause64"]["dall"])
            },
            "jacobian_helical_2tier_w4": {
                42: (s4b["jacobian_helical_2tier_w4"]["id24"]["ov"], s4b["jacobian_helical_2tier_w4"]["fps3x_72f"]["ov"], s4b["jacobian_helical_2tier_w4"]["fps3x_72f"]["ch"], s4b["jacobian_helical_2tier_w4"]["long144f"]["b96_143"]["ov"], s4b["jacobian_helical_2tier_w4"]["long144f"]["b96_143"]["ch"], s4b["jacobian_helical_2tier_w4"]["long144f"]["mid_re"], s4b["jacobian_helical_2tier_w4"]["pause64"]["f76_ch"], s4b["jacobian_helical_2tier_w4"]["pause64"]["dall"])
            },
        }
        for r in s8c["runs"]:
            by_arm[r["arm"]][r["seed"]] = (
                r["id24_f1_24"]["ov"], r["fps3x_f48_72"]["ov"], r["fps3x_f48_72"]["ch"],
                r["long144_f96_144"]["ov"], r["long144_f96_144"]["ch"], r["long144_mid_reexp_24plus"],
                r["pause64_f76_ch"], r["pause64_dall_post_ch"],
            )
        cols = ["ID", "FPS3x_Ov", "FPS3x_Ch", "144f_Ov", "144f_Ch", "MidReExp", "P64_f76", "P64_dall"]
        print(f"{'Arm':26s} | " + " | ".join(f"{c:>13s}" for c in cols))
        for arm, sd in by_arm.items():
            cells = []
            for ci in range(len(cols)):
                vals = [sd[s][ci] for s in sorted(sd)]
                cells.append(f"{st.mean(vals):6.4f}±{st.stdev(vals):.4f}" if len(vals) > 1 else f"{vals[0]:13.4f}")
            print(f"{arm:26s} | " + " | ".join(cells))

    if s8b_p.exists():
        d8b = json.loads(s8b_p.read_text())
        print(f"\n=== Stage 8B (Action-Cond 82M on 4.05M DROID, cost=${d8b['total_est_cost_usd']}) ===")
        by_arm_b: dict[str, list[dict]] = {}
        for r in d8b["train_runs"]:
            by_arm_b.setdefault(r["arm"], []).append(r)
        for arm, runs in by_arm_b.items():
            id_v = [r["id24_f1_24"]["ov"] for r in runs]
            dc_v = [r["id24_zero_dq_delta_ch"] for r in runs]
            f_ov = [r["fps3x_f48_72"]["ov"] for r in runs]
            f_ch = [r["fps3x_f48_72"]["ch"] for r in runs]
            l_ov = [r["long144_f96_144"]["ov"] for r in runs]
            l_ch = [r["long144_f96_144"]["ch"] for r in runs]
            mid = [r["long144_mid_reexp_24plus"] for r in runs]
            p76 = [r["pause64_f76_ch"] for r in runs]
            pda = [r["pause64_dall_post_ch"] for r in runs]
            fmt = lambda xs: f"{st.mean(xs):.4f}±{st.stdev(xs):.4f}" if len(xs) > 1 else f"{xs[0]:.4f}"
            extra = ""
            if "evict144_tau005" in runs[0]:
                ev_p = [r["evict144_tau005"]["evict_pct"] for r in runs]
                ev_kl = [r["evict144_tau005"]["kl"] for r in runs]
                extra = f" | evict={st.mean(ev_p):.1f}% KL={st.mean(ev_kl):.5f}"
            print(
                f"  {arm:26s} (n={len(runs)}): ID={fmt(id_v)} (act_dCh=+{st.mean(dc_v):.3f}) | "
                f"FPS3x={fmt(f_ov)}/{fmt(f_ch)} | 144f={fmt(l_ov)}/{fmt(l_ch)} Mid={fmt(mid)} | "
                f"P64={fmt(p76)} dall={fmt(pda)}{extra}"
            )
        ev = d8b["rollout_and_realism_eval"]
        print("\n--- Stage 8B Oral Fig 1: Mid-ReExp 24+ Closed-Loop Rollouts (n=32, pf=112, gf=16) ---")
        c0 = ev["reexp_n32_oral_fig1"]["copy_last_frame"]
        print(f"  {'copy_last_frame':34s}: PSNR={c0['psnr']:.2f} ReExpPatch={c0['psnr_reexp_patch']:.2f} SSIM11={c0['ssim11']:.4f} LPIPS={c0['lpips']:.4f} DINO={c0['dinov2_cos']:.4f}")
        for k, v in ev["reexp_n32_oral_fig1"]["arms"].items():
            print(f"  {k:34s}: PSNR={v['psnr']:.2f} ReExpPatch={v['psnr_reexp_patch']:.2f} SSIM11={v['ssim11']:.4f} LPIPS={v['lpips']:.4f} DINO={v['dinov2_cos']:.4f} ret={v['kv_retention_frac']*100:.1f}%")
        print("\n--- Stage 8B Zero-Action Pause64 Closed-Loop Rollouts (n=32, pf=76, gf=8) ---")
        p0 = ev["pause64_n32_rollouts"]["copy_last_frame"]
        print(f"  {'copy_last_frame':34s}: PSNR={p0['psnr']:.2f} Mot={p0['psnr_motion']:.2f} SSIM11={p0['ssim11']:.4f} LPIPS={p0['lpips']:.4f}")
        for k, v in ev["pause64_n32_rollouts"]["arms"].items():
            print(f"  {k:34s}: PSNR={v['psnr']:.2f} Mot={v['psnr_motion']:.2f} SSIM11={v['ssim11']:.4f} LPIPS={v['lpips']:.4f} ret={v['kv_retention_frac']*100:.1f}%")
        print("\n--- Stage 8B Unbiased n=128 K=1 Realism (vs 128 disjoint real eps) ---")
        n128 = ev["unbiased_n128_k1_realism"]
        print(f"  Real-vs-Real noise floor: app_MMD2*1e3={n128['real_vs_real_app_mmd2_x1e3']:.3f}, st_MMD2*1e3={n128['real_vs_real_st_mmd2_x1e3']:.3f}")
        c1 = n128["copy_last_frame"]
        print(f"  {'copy_last_frame':34s}: PSNR={c1['psnr']:.2f} Mot={c1['psnr_motion']:.2f} SSIM11={c1['ssim11']:.4f} LPIPS={c1['lpips']:.4f} DINO={c1['dinov2_cos']:.4f} MotL2={c1['dinov2_motion_l2']:.4f} AppMMD={c1['dinov2_app_mmd2_n128_x1e3']:.3f} ST-MMD={c1['dinov2_spatiotemporal_mmd2_n128_x1e3']:.3f}")
        for k, v in n128["arms"].items():
            print(f"  {k:34s}: PSNR={v['psnr']:.2f} Mot={v['psnr_motion']:.2f} SSIM11={v['ssim11']:.4f} LPIPS={v['lpips']:.4f} DINO={v['dinov2_cos']:.4f} MotL2={v['dinov2_motion_l2']:.4f} AppMMD={v['dinov2_app_mmd2_n128_x1e3']:.3f} ST-MMD={v['dinov2_spatiotemporal_mmd2_n128_x1e3']:.3f} ret={v['kv_retention_frac']*100:.1f}%")


if __name__ == "__main__":
    summarize()
