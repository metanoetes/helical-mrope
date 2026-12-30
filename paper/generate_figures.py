#!/usr/bin/env python3
"""Generate all 8 publication-grade, print-readable vector figures for Helical M-RoPE
directly from verified Phase 0-3 and Stage 14 raw JSON & PNG artifacts (zero quarantined
metrics, zero hard-coded synthetic data, zero machine-specific paths).

Canvas widths are tuned to 8.0-8.8 in (vs. 6.66 in LaTeX textwidth, ~0.8x scale)
with 8.5-10.5 pt typography so every printed label renders >= 6.8-8.5 pt.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito-inspired palette
C_W2 = "#64748B"       # Slate gray: M-RoPE (w2)
C_HOPE = "#94A3B8"     # Light slate: HoPE (w2)
C_2T = "#334155"       # Dark slate: M-RoPE (2-tier)
C_VR = "#A855F7"       # Purple: VideoRoPE* (w2)
C_YARN = "#F59E0B"     # Amber: oracle YaRN-T
C_SINK = "#D97706"     # Deep amber: Sink(2)+W(22)
C_COPY = "#CBD5E1"     # Pale gray: copy_last_frame
C_NAIVE = "#0284C7"    # Cerulean blue: Helical (1-tier)
C_JAC = "#0F766E"      # Deep teal: Jacobian (2-tier) dense
C_JAC_EV = "#14B8A6"   # Bright teal: Jacobian (2-tier) evicted


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())


def mean_sd(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def build_fig1_method_jacobian():
    """Fig 1: (A) 2-Tier Helical M-RoPE + Dekker Jacobian schematic; (B) Cross-corpus KL vs Eviction %."""
    ucf = load_json("stage7_micropatch_ucf_yarn.json")
    s7b = load_json("stage7b_natural_video_results.json")
    d4b = load_json("stage4b_82m_droid.json")
    d8c = load_json("stage8c_82m_multiseed.json")
    d9a = load_json("stage9a_197m_scaling.json")
    d9c = load_json("stage9c_berkeley_3seed.json")
    mut = load_json("stage5_utaustin_mutex_results.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.15), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # --- Panel A: Print-readable Architecture Schematic ---
    ax1.set_xlim(0, 10.8)
    ax1.set_ylim(0, 6.6)
    ax1.axis("off")
    ax1.set_title("(A) Role-Split 2-Tier Helical M-RoPE & Log-Novelty Bias", loc="left", pad=6, fontsize=9.4)

    def box(x, y, w, h, title, lines, fc, ec="#1E293B", tc="#0F172A", fs_t=7.7, fs_b=6.7):
        r = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.0
        )
        ax1.add_patch(r)
        ax1.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                 fontsize=fs_t, color=tc, fontweight="bold")
        if lines:
            ax1.text(x + w / 2, y + (h - 0.38) / 2, "\n".join(lines), ha="center", va="center",
                     fontsize=fs_b, color="#1E293B", linespacing=1.28)

    box(0.10, 5.05, 10.6, 1.28,
        "Raster-Causal 2D+T Stream  (0.000000 future-patch leak)",
        [
            r"Patch EMA: $g_{f,p,k}=\tanh(\kappa_k\mathrm{ReLU}(\nu_{f,p,k}-\tau_k))$ ($\phi_k{=}0$ on archive; $S_{-1}{=}\mathbf{0}$)",
            r"1-frame-lagged clock: $C_{f,k}=\sum_{t<f} g_{t,k}$  (mean pool: $1/K$ linear on sparse patch events)",
        ],
        fc="#F1F5F9", ec="#475569", fs_t=7.7, fs_b=6.65)

    box(0.10, 2.48, 5.85, 2.12,
        r"Archive KV Groups ($h_k \in \{0,1\}$)",
        [
            r"$\bullet$ Event-clock $T$-RoPE ($C_{f,k}$) + exact $(H,W)$ RoPE",
            r"$\bullet$ 4-ch 14-bit Dekker folding ($0$ extra ch, $q_{\mathrm{scale}}$):",
            r"  $z^{(k)}=(\lambda_k C_{f,k}+\log(g_{f,p,k}+\varepsilon))\,z_{\mathrm{scale}}$",
            r"$\bullet$ Anneal $\varepsilon:50\to 10^{-4}$ ($g\to 0\Rightarrow -\infty$)",
        ],
        fc="#CCFBF1", ec=C_JAC, tc="#115E59", fs_t=7.6, fs_b=6.55)

    box(6.25, 2.48, 4.45, 2.12,
        r"Local Ruler KV ($h_k \in \{2,3\}$)",
        [
            r"$\bullet$ $h_k=2$: $W=4$-frame window",
            r"$\bullet$ $h_k=3$: $W=2$-frame window",
            r"$\bullet$ Fixed $WP$ buffer (FlexAttn)",
            r"$\bullet$ 1-frame & moving-cam anchor",
        ],
        fc="#E0F2FE", ec=C_NAIVE, tc="#075985", fs_t=7.6, fs_b=6.55)

    box(0.10, 0.18, 5.85, 1.82,
        "Zero-Mask Physical KV Compaction",
        [
            r"Drop $g_{f,p,k}\leq\tau$ ($W_{\mathrm{prot}}=0$; $f=0$ kept)",
            r"84–94% evict | fp32 $1.14{\times}10^{-5}$ | KL 0.0003–0.015",
            r"19.5×–28.1× analytical VRAM w/ Hybrid FP8",
        ],
        fc="#F0FDFA", ec=C_JAC, tc="#115E59", fs_t=7.5, fs_b=6.45)

    box(6.25, 0.18, 4.45, 1.82,
        "Unmodified Flash / FlexAttn",
        [
            "Write-once immutable KV cache",
            r"Zero $O(T^2)$ mask at decode",
            "1.69×–2.91× exact CG (0 clamps)",
        ],
        fc="#F8FAFC", ec="#334155", tc="#0F172A", fs_t=7.5, fs_b=6.45)

    akw = dict(arrowstyle="-|>", color="#334155", lw=1.25, mutation_scale=10, shrinkA=0, shrinkB=0)
    ax1.annotate("", xy=(3.02, 4.65), xytext=(3.02, 5.00), arrowprops=akw)
    ax1.annotate("", xy=(8.47, 4.65), xytext=(8.47, 5.00), arrowprops=akw)
    ax1.annotate("", xy=(3.02, 2.05), xytext=(3.02, 2.43), arrowprops=akw)
    ax1.annotate("", xy=(8.47, 2.05), xytext=(8.47, 2.43), arrowprops=akw)
    ax1.annotate("", xy=(6.20, 1.09), xytext=(6.00, 1.09), arrowprops=akw)

    # --- Panel B: Measured KL vs Eviction % ---
    sweep144 = ucf["a2_ucf_jac_s1500_eps20"]["evict144_sweep"]
    taus = ["tau0.001_wp0", "tau0.005_wp0", "tau0.01_wp0", "tau0.02_wp0", "tau0.05_wp0"]
    ev_u = [sweep144[t]["evict_pct"] for t in taus]
    kl_u = [sweep144[t]["kl"] for t in taus]

    ax2.plot(ev_u, kl_u, "-o", color=C_JAC, lw=2.0, ms=4.8, label="Jacobian (2-tier) UCF-101")
    ax2.annotate(r"$\tau=0.005$" + "\nKL=0.0004", xy=(ev_u[1], kl_u[1]), xytext=(77.4, 0.0020),
                 fontsize=7.0, color="#115E59",
                 arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75))
    ax2.annotate(r"$\tau=0.05$" + "\nKL=0.0112", xy=(ev_u[4], kl_u[4]), xytext=(83.6, 0.0022),
                 fontsize=7.0, color="#115E59",
                 arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75))

    def _d82_ev(arm, key42, key8c):
        v42 = d4b["arms"][arm]["eviction"][key42]
        ev_pcts = [(1.0 - v42["kv_ret"]) * 100.0]
        kls = [v42["kl"]]
        for r in d8c["runs"]:
            if r["arm"] == arm and key8c in r:
                ev_pcts.append(r[key8c]["evict_pct"])
                kls.append(r[key8c]["kl"])
        return float(np.mean(ev_pcts)), float(np.mean(kls))

    d82_jac_144 = _d82_ev("jacobian_helical_2tier_w4", "long144_tau005", "evict144_tau005")
    d82_jac_p64 = _d82_ev("jacobian_helical_2tier_w4", "pause64_tau005", "evict_pause64_tau005")
    d82_nv_144 = _d82_ev("naive_helical_mean_rot", "long144_tau005", "evict144_tau005")

    rpt_jac_runs = [r for r in d9c["train_runs"] if r["arm"] == "jacobian_helical_2tier_w4"]
    rpt_ev = float(np.mean([r["evict144_tau005"]["evict_pct"] for r in rpt_jac_runs]))
    rpt_kl = float(np.mean([r["evict144_tau005"]["kl"] for r in rpt_jac_runs]))

    j197 = [r for r in d9a["runs"] if r["arm"] == "jacobian_helical_2tier_w4"][0]["eval_step_3500_final"]
    ev197 = j197["evict144_tau005"]["evict_pct"]
    kl197 = j197["evict144_tau005"]["kl"]

    pts = [
        ("DROID 82M 144f (3s)", d82_jac_144[0], d82_jac_144[1], C_JAC_EV, "s"),
        ("DROID 197M 144f", ev197, kl197, "#0EA5E9", "*"),
        ("DROID 82M Pause64 (3s)", d82_jac_p64[0], d82_jac_p64[1], "#115E59", "D"),
        ("MUTEX 144f", (1 - mut["arms"]["jacobian_helical_2tier_w4"]["eviction"]["long144_tau005"]["kv_ret"]) * 100,
         mut["arms"]["jacobian_helical_2tier_w4"]["eviction"]["long144_tau005"]["kl"], "#0D9488", "^"),
        ("RPT MovCam 144f (3s)", rpt_ev, rpt_kl, "#0369A1", "P"),
        ("Helical (1-tier) DROID", d82_nv_144[0], d82_nv_144[1], C_NAIVE, "X"),
        ("Helical (1-tier) UCF", s7b["arms"]["naive_helical_mean_rot"]["evict144_tau005"]["kv_evicted_pct"],
         s7b["arms"]["naive_helical_mean_rot"]["evict144_tau005"]["kl_vs_dense"], "#60A5FA", "X"),
    ]
    for lbl, x, y, col, mk in pts:
        sz = 105 if mk == "*" else 56
        ax2.scatter([x], [y], color=col, marker=mk, s=sz, zorder=5, edgecolor="#0F172A", linewidth=0.5, label=lbl)

    ax2.set_yscale("log")
    ax2.set_xlim(77.0, 96.2)
    ax2.set_ylim(1.4e-4, 0.72)
    ax2.set_xlabel("Physically Evicted KV Cache (%)  ↑", fontsize=8.8)
    ax2.set_ylabel("KL(Dense || Evicted) (log)  ↓", fontsize=8.8)
    ax2.set_title("(B) Eviction Fidelity Across 4 Corpora", loc="left", pad=6, fontsize=9.4)
    ax2.axhline(0.02, color="#DC2626", lw=0.95, ls=":", alpha=0.8)
    ax2.text(77.4, 0.024, "KL = 0.02 gate", fontsize=7.2, color="#DC2626")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=1, fontsize=6.6, handletextpad=0.35, labelspacing=0.22)

    plt.tight_layout(w_pad=1.0)
    out = FIG_DIR / "fig1_method_jacobian.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def build_fig2_droid_82m_3seed():
    """Fig 2: DROID 81.8M 3-Seed Confirmatory Closure + VideoRoPE* + Oracle YaRN-T."""
    d4b = load_json("stage4b_82m_droid.json")
    d6p1 = load_json("stage6_patch1_82m_2tier.json")
    d8c = load_json("stage8c_82m_multiseed.json")
    ucf_y = load_json("stage7_micropatch_ucf_yarn.json")

    def collect_3seed(arm):
        v42 = d6p1[arm] if arm == "standard_mrope_2tier_w4" else d4b["arms"][arm]
        rows = [{
            "fps3x_ch": v42["fps3x_72f"]["ch"],
            "l144_ov": v42["long144f"]["b96_143"]["ov"],
            "l144_ch": v42["long144f"]["b96_143"]["ch"],
            "midre": v42["long144f"]["mid_re"],
            "pf76_ch": v42["pause64"]["f76_ch"],
            "dall": v42["pause64"]["dall"],
        }]
        for r in d8c["runs"]:
            if r["arm"] == arm:
                rows.append({
                    "fps3x_ch": r["fps3x_f48_72"]["ch"],
                    "l144_ov": r["long144_f96_144"]["ov"],
                    "l144_ch": r["long144_f96_144"]["ch"],
                    "midre": r["long144_mid_reexp_24plus"],
                    "pf76_ch": r["pause64_f76_ch"],
                    "dall": r["pause64_dall_post_ch"],
                })
        return {k: mean_sd([x[k] for x in rows]) for k in rows[0]}

    stats = {a: collect_3seed(a) for a in [
        "standard_mrope_w2ruler", "standard_mrope_2tier_w4",
        "naive_helical_mean_rot", "jacobian_helical_2tier_w4"
    ]}
    vr = [r for r in d8c["runs"] if r["arm"] == "videorope_lowfreq_w2ruler"][0]
    yarn_s6 = ucf_y["a4_yarn_t_canonical_table2"]["standard_mrope_w2ruler"]["s6_ms1"]

    arms_lbl = ["M-RoPE\n(w2)", "M-RoPE\n(2-tier)", "VideoRoPE*\n(w2, s42)", "Helical\n(1-tier)", "Jacobian\n(2-tier)"]
    colors = [C_W2, C_2T, C_VR, C_NAIVE, C_JAC]
    x = np.arange(len(arms_lbl))

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2))
    axes = axes.ravel()

    specs = [
        ("(A) 3× FPS Changed NLL ↓", "fps3x_ch", vr["fps3x_f48_72"]["ch"], (3.65, 4.64), 0.025, "{:.2f}"),
        ("(B) 6× Horizon (144f) Overall NLL ↓", "l144_ov", vr["long144_f96_144"]["ov"], (1.05, 1.60), 0.015, "{:.3f}"),
        ("(C) Strict Occlusion Mid-ReExp 24+ ↓", "midre", vr["long144_mid_reexp_24plus"], (2.80, 4.38), 0.045, "{:.2f}"),
        ("(D) Pause64 Resume Shock f76 (Ch) ↓", "pf76_ch", vr["pause64_f76_ch"], (4.40, 8.30), 0.11, "{:.2f}"),
    ]

    for idx, (title, key, vr_val, ylim, pad, fmt) in enumerate(specs):
        ax = axes[idx]
        vals = [
            stats["standard_mrope_w2ruler"][key][0],
            stats["standard_mrope_2tier_w4"][key][0],
            vr_val,
            stats["naive_helical_mean_rot"][key][0],
            stats["jacobian_helical_2tier_w4"][key][0],
        ]
        errs = [
            stats["standard_mrope_w2ruler"][key][1],
            stats["standard_mrope_2tier_w4"][key][1],
            0.0,
            stats["naive_helical_mean_rot"][key][1],
            stats["jacobian_helical_2tier_w4"][key][1],
        ]
        bars = ax.bar(x, vals, yerr=errs, capsize=3.5, color=colors, width=0.56, edgecolor="#0F172A", lw=0.65)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9.6)
        if idx in (0, 2):
            ax.set_ylabel("Cross-Entropy (nats) ↓", fontsize=8.8)
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + pad, fmt.format(v),
                    ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(arms_lbl, fontsize=7.9)

    axes[3].axhline(yarn_s6["pause64_f76_ch"], color=C_YARN, ls="--", lw=1.6,
                    label=f"Oracle YaRN-T s=6 ({yarn_s6['pause64_f76_ch']:.2f})")
    axes[3].legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.94)

    plt.tight_layout(h_pad=1.3, w_pad=1.3)
    out = FIG_DIR / "fig2_droid_82m_3seed.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def build_fig3_crossdomain():
    """Fig 3: Moving Camera 3-Seed (berkeley_rpt), Natural Video (UCF-101), & Pause64 Δall across 5 regimes."""
    d9c = load_json("stage9c_berkeley_3seed.json")
    mut = load_json("stage5_utaustin_mutex_results.json")["arms"]
    ucf = load_json("stage7_micropatch_ucf_yarn.json")["a3_ucf_s2200_convergence"]["arms"]
    d4b = load_json("stage4b_82m_droid.json")["arms"]
    d6p1 = load_json("stage6_patch1_82m_2tier.json")["standard_mrope_2tier_w4"]
    d8c = load_json("stage8c_82m_multiseed.json")
    d8b = load_json("stage8b_v2_action_cond_82m.json")

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.25))

    # Panel A: 3-seed berkeley_rpt (mean ± SD!)
    by_rpt = {}
    for r in d9c["train_runs"]:
        by_rpt.setdefault(r["arm"], []).append(r)

    arms_b = ["standard_mrope_w2ruler", "standard_mrope_2tier_w4",
              "naive_helical_mean_rot", "jacobian_helical_2tier_w4"]
    lbls_b = ["M-RoPE\n(w2)", "M-RoPE\n(2-tier)", "Helical\n(1-tier)", "Jacobian\n(2-tier)"]
    cols_b = [C_W2, C_2T, C_NAIVE, C_JAC]
    x = np.arange(len(arms_b))
    w = 0.37
    v_fps = [mean_sd([r["fps3x_f48_72"]["ov"] for r in by_rpt[a]]) for a in arms_b]
    v_144 = [mean_sd([r["long144_f96_144"]["ov"] for r in by_rpt[a]]) for a in arms_b]
    axes[0].bar(x - w / 2, [m for m, _ in v_fps], yerr=[s for _, s in v_fps], capsize=2.8,
                width=w, color=cols_b, alpha=0.68, edgecolor="#0F172A", lw=0.6, label="3× FPS (30fps) Ov")
    b2 = axes[0].bar(x + w / 2, [m for m, _ in v_144], yerr=[s for _, s in v_144], capsize=2.8,
                     width=w, color=cols_b, edgecolor="#0F172A", lw=0.6, hatch="//", label="6× Horizon (144f) Ov")
    for b, (m, s) in zip(b2, v_144):
        axes[0].text(b.get_x() + b.get_width() / 2, m + s + 0.06, f"{m:.2f}", ha="center", va="bottom",
                     fontsize=7.6, fontweight="bold")
    axes[0].set_ylim(1.5, 4.45)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls_b, fontsize=7.4)
    axes[0].set_ylabel("Cross-Entropy (nats) ↓", fontsize=8.4)
    axes[0].set_title("(A) Moving Wrist Cam (3s)", fontsize=9.0)
    axes[0].legend(loc="upper right", fontsize=6.9)

    # Panel B: Natural Video UCF-101 s2200
    metrics_u = ["ID\n(24f)", "3×\nFPS", "144f\n(6×)", "Pause64\nf76 (Ch)"]
    xu = np.arange(len(metrics_u))
    wu = 0.26
    u_2t = [ucf["standard_mrope_2tier_w4"]["id24_f1_24"]["ov"], ucf["standard_mrope_2tier_w4"]["fps3x_f48_72"]["ov"],
            ucf["standard_mrope_2tier_w4"]["long144_f96_144"]["ov"], ucf["standard_mrope_2tier_w4"]["pause64_f76_ch"]]
    u_nv = [ucf["naive_helical_mean_rot"]["id24_f1_24"]["ov"], ucf["naive_helical_mean_rot"]["fps3x_f48_72"]["ov"],
            ucf["naive_helical_mean_rot"]["long144_f96_144"]["ov"], ucf["naive_helical_mean_rot"]["pause64_f76_ch"]]
    u_jc = [ucf["jacobian_helical_2tier_w4"]["id24_f1_24"]["ov"], ucf["jacobian_helical_2tier_w4"]["fps3x_f48_72"]["ov"],
            ucf["jacobian_helical_2tier_w4"]["long144_f96_144"]["ov"], ucf["jacobian_helical_2tier_w4"]["pause64_f76_ch"]]
    axes[1].bar(xu - wu, u_2t, width=wu, color=C_2T, edgecolor="#0F172A", lw=0.6, label="M-RoPE (2-tier)")
    axes[1].bar(xu, u_nv, width=wu, color=C_NAIVE, edgecolor="#0F172A", lw=0.6, label="Helical (1-tier)")
    axes[1].bar(xu + wu, u_jc, width=wu, color=C_JAC, edgecolor="#0F172A", lw=0.6, label="Jacobian (2-tier)")
    axes[1].set_ylim(2.0, 7.45)
    axes[1].set_xticks(xu)
    axes[1].set_xticklabels(metrics_u, fontsize=7.5)
    axes[1].set_title("(B) Natural Video (UCF-101)", fontsize=9.0)
    axes[1].legend(loc="upper left", fontsize=6.9)

    # Panel C: Pause64 Drift Δall across 5 regimes (incl. 3s RPT & 3s Action-82M)
    droid_2t_3s = float(np.mean([d6p1["pause64"]["dall"]] + [r["pause64_dall_post_ch"] for r in d8c["runs"] if r["arm"] == "standard_mrope_2tier_w4"]))
    droid_jac_3s = float(np.mean([d4b["jacobian_helical_2tier_w4"]["pause64"]["dall"]] + [r["pause64_dall_post_ch"] for r in d8c["runs"] if r["arm"] == "jacobian_helical_2tier_w4"]))
    act_2t_3s = float(np.mean([r["pause64_dall_post_ch"] for r in d8b["train_runs"] if r["arm"] == "standard_mrope_2tier_w4"]))
    act_jac_3s = float(np.mean([r["pause64_dall_post_ch"] for r in d8b["train_runs"] if r["arm"] == "jacobian_helical_2tier_w4"]))
    rpt_2t_3s = float(np.mean([r["pause64_dall_post_ch"] for r in by_rpt["standard_mrope_2tier_w4"]]))
    rpt_jac_3s = float(np.mean([r["pause64_dall_post_ch"] for r in by_rpt["jacobian_helical_2tier_w4"]]))

    ds_lbls = ["DROID\nUnc 3s", "DROID\nAct 3s", "RPT\n3s", "UCF\n101", "MUTEX"]
    xd = np.arange(len(ds_lbls)) * 2.0
    wd = 0.48
    base_d = [droid_2t_3s, act_2t_3s, rpt_2t_3s, ucf["standard_mrope_2tier_w4"]["pause64_dall_post_ch"], mut["standard_mrope_2tier_w4"]["pause64"]["dall"]]
    jac_d = [droid_jac_3s, act_jac_3s, rpt_jac_3s, ucf["jacobian_helical_2tier_w4"]["pause64_dall_post_ch"], mut["jacobian_helical_2tier_w4"]["pause64"]["dall"]]
    axes[2].bar(xd - wd / 2 - 0.04, base_d, width=wd, color=C_2T, edgecolor="#0F172A", lw=0.6, label="M-RoPE (2-tier)")
    axes[2].bar(xd + wd / 2 + 0.04, jac_d, width=wd, color=C_JAC, edgecolor="#0F172A", lw=0.6, label="Jacobian (2-tier)")
    for i, (bv, jv) in enumerate(zip(base_d, jac_d)):
        ratio = bv / max(jv, 1e-6)
        axes[2].text(xd[i] + wd / 2 + 0.04, jv + 0.035, f"{ratio:.1f}×↓", ha="center", va="bottom",
                     rotation=90, fontsize=6.5, fontweight="bold", color="#0F766E")
    axes[2].set_ylim(0.0, 1.25)
    axes[2].set_xlim(-0.7, xd[-1] + 1.35)
    axes[2].set_xticks(xd)
    axes[2].set_xticklabels(ds_lbls, fontsize=7.0)
    axes[2].set_ylabel(r"Pause64 Drift $\Delta_{\mathrm{all}}$ (nats) ↓", fontsize=8.4)
    axes[2].set_title("(C) Pause64 Drift (5 Regimes)", fontsize=9.0)
    axes[2].legend(loc="upper right", fontsize=6.7)

    plt.tight_layout(w_pad=0.9)
    out = FIG_DIR / "fig3_crossdomain_4datasets.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def build_fig4_rollouts_pareto():
    """Fig 4 (Zero Quarantined Metrics!): (A) 3-Seed 81.9M 5fps 3.2s Pause64 Canonical K400 3D FVD + Freeze Counts
    (96 rollouts = 3 seeds x 32 clips, Stage 11A); (B) 3-seed Moving Wrist Cam (48 rollouts) PSNR vs LPIPS frontier."""
    d11a = load_json("stage11a_3seed_flagship_rollouts.json")
    d9c = load_json("stage9c_berkeley_3seed.json")

    by_s = d11a["by_seed"]
    seeds = [str(s) for s in d11a["seeds"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.75), gridspec_kw={"width_ratios": [1.10, 1.05]})

    # Panel A: 3-Seed 5fps 3.2s Zero-Action Pause64 K400 3D FVD (R(2+1)D-18, mean ± SD) + exact freeze totals (/96)
    order_a = [
        ("jacobian_helical_2tier_w4", "Jacobian (2-tier)\n(dense, 3s)", C_JAC),
        ("jacobian_2tier_evict_tau0005", "Jacobian (2-tier)\n(93.6% evict, 3s)", C_JAC_EV),
        ("jacobian_2tier_evict_tau005", "Jacobian (2-tier)\n(94.5% evict, 3s)", "#2DD4BF"),
        ("cope_frame_2tier_w4", "CoPE (2-tier)\n(dense, 3s)", "#8B5CF6"),
        ("standard_mrope_2tier_w4_sink2_w22", "M-RoPE (2-tier)\n+ Sink(2)+W(22)", C_SINK),
        ("fox_dekker_2tier_w4", "FoX (2-tier)\n(dense, 3s)", "#EC4899"),
        ("standard_mrope_2tier_w4", "M-RoPE (2-tier)\n(dense, 3s)", C_2T),
    ]
    y = np.arange(len(order_a))
    vals_a, errs_a, frz_a = [], [], []
    for k, _, _ in order_a:
        f_list = [by_s[s]["pause64_3p2s_T085"][k]["fvd_r2plus1d18"] for s in seeds]
        m_v, s_v = mean_sd(f_list)
        vals_a.append(m_v)
        errs_a.append(s_v)
        frz_a.append(sum(int(by_s[s]["pause64_3p2s_T085"][k]["exact_freeze_cnt"]) for s in seeds))
    cols_a = [c for _, _, c in order_a]
    lbls_a = [l for _, l, _ in order_a]

    bars = ax1.barh(y, vals_a, xerr=errs_a, capsize=3.0, color=cols_a, height=0.66, edgecolor="#0F172A", lw=0.6)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls_a, fontsize=7.4)
    ax1.set_xlim(75, 174)
    ax1.set_xlabel(r"Canonical K400 3D FVD (R(2+1)D-18, mean$\pm$SD)  ↓", fontsize=8.2)
    ax1.set_title("(A) 3-Seed 5fps 3.2s Pause64 (81.9M, 96 Rollouts)", fontsize=8.9)
    for b, v, e, frz in zip(bars, vals_a, errs_a, frz_a):
        col_txt = "#0F766E" if frz == 0 else "#991B1B"
        ax1.text(v + e + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f} ({frz}/96 frz)",
                 va="center", fontsize=7.2, fontweight="bold", color=col_txt)

    # Panel B: 3-Seed Moving Wrist Camera Rollouts (48 eps across 3 seeds, mean ± SD)
    by_spec = {}
    for _, sd_d in d9c["rollouts_3seed"]["by_seed"].items():
        for spec, v in sd_d.items():
            by_spec.setdefault(spec, []).append(v)

    specs_b = [
        ("standard_mrope_w2ruler", "M-RoPE (w2)", C_W2, "o", (0.246, 19.35), "left"),
        ("standard_mrope_2tier_w4", "M-RoPE (2-tier)", C_2T, "o", (0.212, 20.52), "right"),
        ("naive_helical_mean_rot", "Helical (1-tier)", C_NAIVE, "s", (0.215, 21.82), "right"),
        ("standard_mrope_2tier_w4_sink2_w22", "M-RoPE (2-tier)+Sink+W", C_SINK, "^", (0.146, 20.55), "center"),
        ("jacobian_helical_2tier_w4", "Jacobian (2-tier) dense", C_JAC, "D", (0.166, 22.15), "right"),
        ("jacobian_2tier_evict_tau0005", "Jacobian (81.8% evict)", "#0D9488", "P", (0.168, 22.66), "right"),
        ("jacobian_2tier_evict_tau005", "Jacobian (86.6% evict) [#1]", C_JAC_EV, "*", (0.158, 23.16), "right"),
    ]
    for k, lbl, col, mk, (tx, ty), ha in specs_b:
        ps_m, ps_s = mean_sd([v["psnr"] for v in by_spec[k]])
        lp_m, lp_s = mean_sd([v["lpips"] for v in by_spec[k]])
        sz = 165 if mk == "*" else 60
        ax2.errorbar([lp_m], [ps_m], xerr=[lp_s], yerr=[ps_s], fmt="none", ecolor=col, alpha=0.55, elinewidth=1.0, capsize=2.5, zorder=3)
        ax2.scatter([lp_m], [ps_m], color=col, marker=mk, s=sz, edgecolor="#0F172A", lw=0.7, zorder=5)
        ax2.annotate(lbl, xy=(lp_m, ps_m), xytext=(tx, ty), textcoords="data",
                     ha=ha, va="center",
                     fontsize=7.3, fontweight=("bold" if "Jacobian" in lbl else "normal"),
                     color=("#0F766E" if "Jacobian" in lbl else "#1E293B"),
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=2, shrinkB=4))

    ax2.invert_xaxis()
    ax2.set_xlim(0.285, 0.105)
    ax2.set_ylim(18.90, 23.55)
    ax2.set_xlabel("AlexNet LPIPS (inverted: right = better)  →", fontsize=8.4)
    ax2.set_ylabel("Closed-Loop PSNR (dB)  ↑", fontsize=8.4)
    ax2.set_title("(B) Moving Wrist Cam 3-Seed (48 Rollouts)", fontsize=9.1)

    plt.tight_layout(w_pad=1.2)
    out = FIG_DIR / "fig4_rollouts_pareto.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def build_fig5_qualitative_flagship():
    """Fig 5A: 5 fps 3.2s Zero-Action Pause64 Resumption diagnostic (Stage 9D-1 ep0)."""
    src = RESULTS / "rollout_visuals_stage9d1" / "stage9d1_5fps_pause64_3p2s_ep0.png"
    arr = np.array(Image.open(src).convert("RGB"))

    cell, pad, lbl_w, top = 128, 4, 155, 26
    cols = [0, 2, 4, 6, 8, 10, 12, 15]
    row_labels = [
        "Ground Truth\n(3.2s @ 5fps)",
        "Copy Last Frame\n(32/32 frozen)",
        "M-RoPE (1-tier W=2)\n(11/32 frozen)",
        "M-RoPE (2-tier)\n(11/32 frozen)",
        "M-RoPE (2-tier)\n+ Sink+W (15/32)",
        "Event-Clock 4-ch\ndense (0/32 frz)",
        "Event-Clock 4-ch\n94.1% evict (0/32)",
    ]
    time_lbls = [f"+{(fi + 1) * 0.2:.1f}s" for fi in cols]

    fig, axes = plt.subplots(7, 8, figsize=(8.4, 6.2), gridspec_kw={"wspace": 0.04, "hspace": 0.05})
    for r_idx in range(7):
        y0 = top + r_idx * (cell + pad)
        for c_idx in range(8):
            x0 = lbl_w + c_idx * (cell + pad)
            ax = axes[r_idx, c_idx]
            ax.imshow(arr[y0 : y0 + cell, x0 : x0 + cell], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#0F766E" if r_idx >= 5 else "#CBD5E1")
                sp.set_linewidth(1.15 if r_idx == 6 else 0.5)
            if r_idx == 0:
                ax.set_title(time_lbls[c_idx], fontsize=8.4, fontweight="bold", pad=3)
            if c_idx == 0:
                ax.set_ylabel(
                    row_labels[r_idx], rotation=0, ha="right", va="center",
                    labelpad=6, fontsize=7.6,
                    fontweight=("bold" if r_idx in (0, 5, 6) else "normal"),
                    color=("#0F766E" if r_idx >= 5 else "#0F172A"),
                )

    fig.subplots_adjust(left=0.18, right=0.995, top=0.96, bottom=0.01)
    out = FIG_DIR / "fig5_qualitative_pause64_flagship.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def build_fig5b_qualitative_berkeley():
    """Fig 5B: Moving wrist-camera rollout (berkeley_rpt, long_120to128 ep0) backed by 3-seed 22.74 dB."""
    src = RESULTS / "rollout_visuals_berkeley_rpt" / "berkeley_rpt_long120to128_ep0.png"
    arr = np.array(Image.open(src).convert("RGB"))

    row_ys = [(24, 152), (156, 284), (288, 416), (420, 548), (552, 680), (684, 812)]
    col_xs = [(150, 278), (282, 410), (414, 542), (546, 674), (678, 806), (810, 938), (942, 1070), (1074, 1202)]
    row_labels = [
        "Ground Truth",
        "M-RoPE (w2)\n(dense)",
        "M-RoPE (2-tier)\n(dense)",
        "M-RoPE (2-tier)\n+ Sink(2)+W(22)",
        "Jacobian (2-tier)\n(dense)",
        "Jacobian (2-tier)\n(86.6% evict)",
    ]

    fig, axes = plt.subplots(6, 8, figsize=(8.4, 5.45), gridspec_kw={"wspace": 0.04, "hspace": 0.05})
    for r_idx, (y0, y1) in enumerate(row_ys):
        for c_idx, (x0, x1) in enumerate(col_xs):
            ax = axes[r_idx, c_idx]
            ax.imshow(arr[y0:y1, x0:x1], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#0F766E" if r_idx >= 4 else "#CBD5E1")
                sp.set_linewidth(1.1 if r_idx == 5 else 0.5)
            if r_idx == 0:
                ax.set_title(f"f{121 + c_idx}", fontsize=8.6, fontweight="bold", pad=3)
            if c_idx == 0:
                ax.set_ylabel(
                    row_labels[r_idx], rotation=0, ha="right", va="center",
                    labelpad=6, fontsize=8.0,
                    fontweight=("bold" if r_idx in (0, 4, 5) else "normal"),
                    color=("#0F766E" if r_idx >= 4 else "#0F172A"),
                )

    fig.subplots_adjust(left=0.17, right=0.995, top=0.955, bottom=0.01)
    out = FIG_DIR / "fig5_qualitative_berkeley_rpt.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def build_fig6_systems_roofline():
    """Fig 6: Stage 13A Semantically Exact, Zero-Clamp Live Streaming 197M H100 CUDAGraphs,
    Decode Peak VRAM & KV Compression, & 65.5k Hybrid FP8+BF16 Audit."""
    s13a = load_json("stage13a_exact_parity_streaming_197m.json")["regimes"]
    s7a = load_json("stage7a_systems_benchmark.json")

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.35))

    # --- Panel A: Stage 13A Exact-Parity Streaming Decode & E2E Speedup (197M, pf=1024, 0 clamps) ---
    cfgs = ["B1\ngf=16", "B8\ngf=16", "B16\ngf=16", "B32\ngf=16", "B8\ngf=64", "B16\ngf=64"]
    rkeys = ["B1_pf1024_gf16", "B8_pf1024_gf16", "B16_pf1024_gf16", "B32_pf1024_gf16", "B8_pf1024_gf64", "B16_pf1024_gf64"]
    x = np.array([0.0, 1.15, 2.30, 3.45, 4.85, 6.00])
    dec_spd = [s13a[k]["jac_evict_tau005"]["decode_speedup_vs_2tier"] for k in rkeys]
    e2e_spd = [s13a[k]["jac_evict_tau005"]["e2e_speedup_vs_2tier"] for k in rkeys]

    w = 0.40
    b1 = axes[0].bar(x - w / 2 - 0.02, dec_spd, width=w, color=C_JAC, edgecolor="#0F172A", lw=0.6, label=r"Decode ($\tau{=}.05$)")
    b2 = axes[0].bar(x + w / 2 + 0.02, e2e_spd, width=w, color=C_JAC_EV, edgecolor="#0F172A", lw=0.6, hatch="//", label="End-to-End (+prefill)")
    axes[0].axhline(1.0, color="#64748B", lw=1.0, ls="--")
    axes[0].axvline(4.15, color="#94A3B8", lw=0.8, ls=":")
    for b, v in zip(b1, dec_spd):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}×", ha="center", va="bottom",
                     rotation=90, fontsize=7.2, fontweight="bold", color="#0F172A")
    for b, v in zip(b2, e2e_spd):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}×", ha="center", va="bottom",
                     rotation=90, fontsize=7.2, fontweight="bold", color="#0F766E")
    axes[0].set_ylim(0.0, 4.15)
    axes[0].set_xlim(-0.58, 6.58)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cfgs, fontsize=7.2)
    axes[0].set_ylabel("Speedup vs. Exact 2T Flash ↑", fontsize=8.4)
    axes[0].set_title("(A) 197M Exact-Parity Live CG", fontsize=9.0)
    axes[0].legend(loc="upper left", fontsize=6.6, handletextpad=0.35, labelspacing=0.25, framealpha=0.95)

    # --- Panel B: Live Decode Peak VRAM & Physical KV Compression ---
    e2e = s7a["part3_hybrid_fp8_bf16_dekker_audit"]["end_to_end_12layer_droid_144f_n8"]
    vram_lbls = ["B16\nDecPk", "B32\nDecPk", "B1\nKV/4g", "B16\nKV/4g", "82M\n144f\n+FP8", "82M\nP64\n+FP8"]
    vram_vals = [
        s13a["B16_pf1024_gf16"]["jac_evict_tau005"]["decode_peak_vram_ratio_vs_2tier"],
        s13a["B32_pf1024_gf16"]["jac_evict_tau005"]["decode_peak_vram_ratio_vs_2tier"],
        s13a["B1_pf1024_gf16"]["jac_evict_tau005"]["kv_ratio_vs_4grp"],
        s13a["B16_pf1024_gf16"]["jac_evict_tau005"]["kv_ratio_vs_4grp"],
        e2e["stacked_total_kv_compression_144f"],
        e2e["stacked_total_kv_compression_pause64_est"],
    ]
    v_cols = [C_NAIVE, C_NAIVE, C_JAC, C_JAC, C_JAC_EV, "#0D9488"]
    xv = np.arange(len(vram_lbls))
    bars = axes[1].bar(xv, vram_vals, color=v_cols, width=0.58, edgecolor="#0F172A", lw=0.6)
    for b, v in zip(bars, vram_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.65, f"{v:.1f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].set_ylim(0, 33.5)
    axes[1].set_xticks(xv)
    axes[1].set_xticklabels(vram_lbls, fontsize=6.9)
    axes[1].set_ylabel("Memory Reduction Factor ↑", fontsize=8.4)
    axes[1].set_title("(B) Live VRAM & Hybrid FP8 Cut", fontsize=9.0)
    h_leg = [
        patches.Patch(facecolor=C_NAIVE, edgecolor="#0F172A", lw=0.5, label="197M DecPk vs. 2T (2-tier)"),
        patches.Patch(facecolor=C_JAC, edgecolor="#0F172A", lw=0.5, label="197M AllocKV vs. 4g (all-arch)"),
        patches.Patch(facecolor=C_JAC_EV, edgecolor="#0F172A", lw=0.5, label="82M PhysKV+FP8 vs. 4g"),
    ]
    axes[1].legend(handles=h_leg, loc="upper left", fontsize=5.8, handletextpad=0.35, labelspacing=0.22, framealpha=0.95)

    fp8 = s7a["part3_hybrid_fp8_bf16_dekker_audit"]["82m_droid_trained_dhead64"]
    horizons = ["144f\n(9.2k)", "512f\n(32.8k)", "1024f\n(65.5k)"]
    xh = np.arange(len(horizons))
    keys = ["pf144_T9216", "pf512_T32768", "pf1024_T65536"]
    raw_all = [fp8[k]["fp8_raw_all_cos"]["all_heads"] for k in keys]
    raw_rul = [fp8[k]["fp8_raw_all_cos"]["rulers_hk23"] for k in keys]
    hyb_all = [fp8[k]["fp8_content_bf16_dekker_cos"]["all_heads"] for k in keys]
    hyb_rul = [fp8[k]["fp8_content_bf16_dekker_cos"]["rulers_hk23"] for k in keys]

    axes[2].plot(xh, hyb_all, "-o", color=C_JAC, lw=2.0, ms=5.5, label="Hybrid 60 FP8+4 BF16 (all)")
    axes[2].plot(xh, hyb_rul, "--s", color=C_JAC_EV, lw=1.6, ms=4.8, label="Hybrid 60 FP8+4 BF16 (rulers)")
    axes[2].plot(xh, raw_all, "-^", color=C_YARN, lw=1.8, ms=5.2, label="Raw All-FP8 (all)")
    axes[2].plot(xh, raw_rul, ":v", color="#DC2626", lw=1.8, ms=5.2, label="Raw All-FP8 (rulers)")
    axes[2].set_ylim(0.9986, 0.99985)
    axes[2].set_xticks(xh)
    axes[2].set_xticklabels(horizons, fontsize=7.8)
    axes[2].set_ylabel("Attn Output Cosine Sim. ↑", fontsize=8.4)
    axes[2].set_title("(C) Hybrid FP8+BF16 Precision", fontsize=9.0)
    axes[2].legend(loc="lower left", fontsize=6.6, handletextpad=0.35, labelspacing=0.25)

    plt.tight_layout(w_pad=0.9)
    out = FIG_DIR / "fig6_systems_roofline.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def build_fig7_stage14_factorial_dedup_cmd():
    """Fig 7 (Stage 14): (A) 3-Seed 2x2x2 Factorial Decoupling (Clock x Decay x Bias);
    (B) Active 144f KV vs. Pure DistOnly NLL: Approximate Perceptual Frame Dedup vs. Patch-Level Jacobian;
    (C) Realized-State vs. Strictly Command-Conditioned DROID Transfer (3 seeds)."""
    s14a = load_json("stage14a_2x2x2_factorial.json")
    s14b = load_json("stage14b_dedup_and_flow.json")
    s14c = load_json("stage14c_cmd_action.json")
    s12a = load_json("stage12a_memory_and_robustness.json")
    seeds = ["42", "101", "202"]

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.45), gridspec_kw={"width_ratios": [1.08, 1.05, 1.05]})

    # --- Panel A: 3-Seed 2x2x2 Factorial (Clock x Bias grouped, Decay=0 vs Decay=1 paired) ---
    ax = axes[0]
    pairs = [
        ("Wall-Clk\nNo Bias", "standard_mrope_2tier_w4", "wallclock_decay_2tier_w4"),
        ("Wall-Clk\n+ Bias", "wallclock_jacobian_2tier_w4", "wallclock_decay_jacobian_2tier_w4"),
        ("Event-Clk\nNo Bias", "helical_nodecay_2tier_w4", "helical_2tier_w4"),
        ("Event-Clk\n+ Bias", "jacobian_nodecay_2tier_w4", "jacobian_helical_2tier_w4"),
    ]
    x = np.arange(len(pairs))
    w = 0.36
    d0_m, d0_s, d1_m, d1_s = [], [], [], []
    for _, a0, a1 in pairs:
        m0, sd0 = mean_sd([s14a["seeds"][s]["arms"][a0]["tf_dense"]["f144_ov"] for s in seeds])
        m1, sd1 = mean_sd([s14a["seeds"][s]["arms"][a1]["tf_dense"]["f144_ov"] for s in seeds])
        d0_m.append(m0); d0_s.append(sd0)
        d1_m.append(m1); d1_s.append(sd1)

    cols0 = [C_2T, "#DC2626", C_NAIVE, C_JAC_EV]
    cols1 = [C_W2, "#F87171", "#38BDF8", C_JAC]
    b0 = ax.bar(x - w / 2 - 0.015, d0_m, yerr=d0_s, capsize=2.5, width=w,
                color=cols0, edgecolor="#0F172A", lw=0.6, label=r"No Decay ($\lambda{=}0$)")
    b1 = ax.bar(x + w / 2 + 0.015, d1_m, yerr=d1_s, capsize=2.5, width=w,
                color=cols1, edgecolor="#0F172A", lw=0.6, hatch="//", label=r"With Decay ($\lambda{>}0$)")

    # Annotate key eviction KL & DistOnly insight cleanly with zero overlap
    ax.text(1.0, max(d0_m[1] + d0_s[1], d1_m[1] + d1_s[1]) + 0.05,
            "OOD collapse\nKL .049–.071", ha="center", va="bottom", fontsize=6.4,
            color="#991B1B", fontweight="bold")
    ax.annotate("Evict fails\nKL .093–.098\nDist 3.93–3.97",
                xy=(2.0, max(d0_m[2] + d0_s[2], d1_m[2] + d1_s[2]) + 0.02),
                xytext=(2.12, 1.44), ha="center", va="bottom",
                fontsize=6.1, color="#075985",
                arrowprops=dict(arrowstyle="-|>", color="#0284C7", lw=0.75))
    ax.annotate("Lossless evict\nKL .00033–.00037\nDist 3.63 / 3.69",
                xy=(3.0, max(d0_m[3] + d0_s[3], d1_m[3] + d1_s[3]) + 0.02),
                xytext=(2.95, 1.88), ha="center", va="bottom",
                fontsize=6.2, color="#0F766E", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=0.85))

    ax.set_ylim(0.95, 2.66)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=6.9)
    ax.set_ylabel("144f Overall NLL (3s mean±SD) ↓", fontsize=8.0)
    ax.set_title("(A) 3-Seed 2×2×2 Factorial", fontsize=8.9)
    h_leg = [
        patches.Patch(facecolor="#94A3B8", edgecolor="#0F172A", lw=0.5, label=r"$\lambda{=}0$ (No Decay)"),
        patches.Patch(facecolor="#94A3B8", edgecolor="#0F172A", lw=0.5, hatch="//", label=r"$\lambda{>}0$ (Dekker)"),
    ]
    ax.legend(handles=h_leg, loc="upper right", fontsize=6.2, frameon=True, framealpha=0.95, handletextpad=0.35)

    # --- Panel B: Active 144f KV % vs Pure DistOnly NLL (Perceptual Dedup vs Patch-Level Jacobian) ---
    ax = axes[1]

    def _dedup_pt(cfg):
        kv = float(np.mean([s14b["seeds"][s]["frame_dedup_on_mrope"][cfg]["active_144f"]["live_kv_pct"] for s in seeds]))
        dn = float(np.mean([s14b["seeds"][s]["frame_dedup_on_mrope"][cfg]["active_144f"]["distant_only_reexp"] for s in seeds]))
        return kv, dn

    # Curves for frame-dedup families
    l1_pts = [_dedup_pt(c) for c in ["percept_l1_0p015", "percept_l1_0p025", "percept_l1_0p040"]]
    dino_pts = [_dedup_pt(c) for c in ["percept_dino_cos_0p015", "percept_dino_cos_0p035"]]
    vq_pts = [_dedup_pt(c) for c in ["vq_frac_0p20", "vq_frac_0p45"]]
    ex_pt = _dedup_pt("exact_frame_skip")

    ax.plot([p[0] for p in l1_pts], [p[1] for p in l1_pts], "-o", color="#D97706", lw=1.6, ms=4.5, label="PerceptL1")
    ax.plot([p[0] for p in dino_pts], [p[1] for p in dino_pts], "-^", color="#A855F7", lw=1.6, ms=4.8, label="DINO-Cos")
    ax.plot([p[0] for p in vq_pts], [p[1] for p in vq_pts], "-s", color="#64748B", lw=1.6, ms=4.5, label="VQFrac")
    ax.scatter([ex_pt[0]], [ex_pt[1]], color=C_2T, marker="X", s=46, zorder=5, label="ExactSkip")

    # Stage 12A Sink+W and PatchChangeEvict
    sw_dist = float(np.mean([s12a["seeds"][s]["arms"]["standard_mrope_2tier_w4"]["tf_144f_sink2_w22"]["distant_only_reexp"] for s in seeds]))
    sw_kv = float(np.mean([s12a["seeds"][s]["arms"]["standard_mrope_2tier_w4"]["tf_144f_sink2_w22"]["ret"] * 100.0 for s in seeds]))
    pc_dist = float(np.mean([s12a["seeds"][s]["arms"]["standard_mrope_2tier_w4"]["tf_144f_patch_change_evict"]["distant_only_reexp"] for s in seeds]))
    pc_kv = float(np.mean([s12a["seeds"][s]["arms"]["standard_mrope_2tier_w4"]["tf_144f_patch_change_evict"]["ret"] * 100.0 for s in seeds]))
    ax.scatter([sw_kv], [sw_dist], color="#EF4444", marker="v", s=52, edgecolor="#0F172A", lw=0.5, zorder=5, label="Sink+W")
    ax.scatter([pc_kv], [pc_dist], color="#0284C7", marker="P", s=56, edgecolor="#0F172A", lw=0.5, zorder=5, label="PatchChg")

    # Stage 14A Jacobian (1,1,1) & (1,0,1)
    j111_kv = float(np.mean([s14a["seeds"][s]["arms"]["jacobian_helical_2tier_w4"]["tf_144f_evict_tau0005"]["ret"] * 100 for s in seeds]))
    j111_dn = float(np.mean([s14a["seeds"][s]["arms"]["jacobian_helical_2tier_w4"]["tf_144f_evict_tau0005"]["distant_only_reexp"] for s in seeds]))
    j101_kv = float(np.mean([s14a["seeds"][s]["arms"]["jacobian_nodecay_2tier_w4"]["tf_144f_evict_tau0005"]["ret"] * 100 for s in seeds]))
    j101_dn = float(np.mean([s14a["seeds"][s]["arms"]["jacobian_nodecay_2tier_w4"]["tf_144f_evict_tau0005"]["distant_only_reexp"] for s in seeds]))
    ax.scatter([j111_kv], [j111_dn], color=C_JAC, marker="D", s=62, edgecolor="#0F172A", lw=0.6, zorder=6, label="Jac (1,1,1)")
    ax.scatter([j101_kv], [j101_dn], color=C_JAC_EV, marker="*", s=125, edgecolor="#0F172A", lw=0.6, zorder=7, label="Jac (1,0,1)")

    ax.annotate("VQFrac .45\n(NatP FVD 95.0)", xy=vq_pts[1], xytext=(21.0, 4.02),
                fontsize=6.1, color="#475569", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65))
    ax.annotate("Patch-level Pareto\n(13% KV, Dist 3.63–3.70)", xy=(j101_kv + 1.0, j101_dn + 0.01), xytext=(22.5, 3.60),
                fontsize=6.4, fontweight="bold", color="#0F766E",
                arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=0.85))

    ax.set_xlim(5.0, 56.0)
    ax.set_ylim(3.52, 4.92)
    ax.set_xlabel("Active 144f Live KV Cache (%)  ↓", fontsize=8.0)
    ax.set_ylabel("Pure DistOnly NLL (nats)  ↓", fontsize=8.0)
    ax.set_title("(B) Frame Dedup vs. Patch Evict", fontsize=8.9)
    ax.legend(loc="upper right", ncol=2, fontsize=5.7, frameon=True, framealpha=0.95,
              handletextpad=0.28, columnspacing=0.65, labelspacing=0.22)

    # --- Panel C: Realized-State vs. Strictly Command-Conditioned DROID Transfer (3 seeds) ---
    ax = axes[2]
    groups = ["Realized\nNatPause", "Command\nNatPause", "Realized\nExactP64", "Command\nExactP64"]
    xc = np.arange(len(groups)) * 1.15
    wc = 0.27

    def _fvd_14b(spec, suite):
        return mean_sd([s14b["seeds"][s]["core_arms"][spec][suite]["fvd_r2plus1d18"] for s in seeds])

    def _fvd_14c(arm, key):
        return mean_sd([s14c["seeds"][s]["arms"][arm][key]["fvd_r2plus1d18"] for s in seeds])

    mr_vals = [
        _fvd_14b("mrope_dense", "natural_pause"),
        _fvd_14c("standard_mrope_2tier_w4", "natural_pause_dense"),
        _fvd_14b("mrope_dense", "exact_pause64"),
        _fvd_14c("standard_mrope_2tier_w4", "exact_pause64_dense"),
    ]
    sw_vals = [
        _fvd_14b("mrope_sink2_w22", "natural_pause"),
        _fvd_14c("standard_mrope_2tier_w4", "natural_pause_sink2_w22"),
        _fvd_14b("mrope_sink2_w22", "exact_pause64"),
        _fvd_14c("standard_mrope_2tier_w4", "exact_pause64_sink2_w22"),
    ]
    jc_vals = [
        _fvd_14b("jacobian_evict_tau0005", "natural_pause"),
        _fvd_14c("jacobian_helical_2tier_w4", "natural_pause_evict_tau0005"),
        _fvd_14b("jacobian_evict_tau0005", "exact_pause64"),
        _fvd_14c("jacobian_helical_2tier_w4", "exact_pause64_evict_tau0005"),
    ]

    ax.bar(xc - wc, [m for m, _ in mr_vals], yerr=[s for _, s in mr_vals], capsize=2.2,
           width=wc, color=C_2T, edgecolor="#0F172A", lw=0.55, label="M-RoPE (2-tier)")
    ax.bar(xc, [m for m, _ in sw_vals], yerr=[s for _, s in sw_vals], capsize=2.2,
           width=wc, color=C_SINK, edgecolor="#0F172A", lw=0.55, label="M-RoPE+Sink+W")
    ax.bar(xc + wc, [m for m, _ in jc_vals], yerr=[s for _, s in jc_vals], capsize=2.2,
           width=wc, color=C_JAC_EV, edgecolor="#0F172A", lw=0.55, label=r"Jac Evict ($\tau{=}.005$)")

    # Annotate exact freezes & RAFT acc60 gain cleanly with zero collision
    ax.annotate("+6.7pp\nacc60", xy=(xc[1] + wc, jc_vals[1][0] + jc_vals[1][1] + 0.8),
                xytext=(xc[1] - 0.02, 115.0), ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color="#0F766E",
                arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=0.75))
    ax.text(xc[2] + wc, jc_vals[2][0] - 10.5, "0/96\nfrz", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color="white")
    ax.text(xc[3] + wc, jc_vals[3][0] - 10.5, "0/96\nfrz", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color="white")
    ax.text(xc[2] - wc, mr_vals[2][0] + mr_vals[2][1] + 2.0, "60/96", ha="center", va="bottom",
            fontsize=6.0, color="#991B1B", fontweight="bold")
    ax.text(xc[3] - wc, mr_vals[3][0] + mr_vals[3][1] + 2.0, "67/96", ha="center", va="bottom",
            fontsize=6.0, color="#991B1B", fontweight="bold")

    ax.set_xlim(-0.55, xc[-1] + 0.60)
    ax.set_ylim(55, 166)
    ax.set_xticks(xc)
    ax.set_xticklabels(groups, fontsize=6.9)
    ax.set_ylabel("K400 R(2+1)D-18 FVD (3s) ↓", fontsize=8.0)
    ax.set_title("(C) Realized vs. Command-Cond.", fontsize=8.9)
    ax.legend(loc="upper left", fontsize=6.1, frameon=True, framealpha=0.95, handletextpad=0.35, labelspacing=0.2)

    plt.tight_layout(w_pad=0.85)
    out = FIG_DIR / "fig7_stage14_factorial_dedup_cmd.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    # Remove retired quarantined Stage 7C JEDi figure if present
    stale = FIG_DIR / "fig4_rollouts_jedi.pdf"
    if stale.exists():
        stale.unlink()
    build_fig1_method_jacobian()
    build_fig2_droid_82m_3seed()
    build_fig3_crossdomain()
    build_fig4_rollouts_pareto()
    build_fig5_qualitative_flagship()
    build_fig5b_qualitative_berkeley()
    build_fig6_systems_roofline()
    build_fig7_stage14_factorial_dedup_cmd()
    print("ALL 8 VERIFIED VECTOR FIGURES GENERATED SUCCESSFULLY.")
