"""Generate crisp publication figures for Helical M-RoPE v2.1 camera-ready manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
})

C_TEAL = "#0D6B6E"
C_EMERALD = "#059669"
C_BLUE = "#2563EB"
C_ORANGE = "#D95F02"
C_RED = "#DC2626"
C_SLATE = "#475569"
C_PURPLE = "#7C3AED"
C_AMBER = "#D97706"


def make_fig1_v21_arch_and_channel_ablation() -> None:
    """Fig. 1: 2-Channel Key-Bias + 2 NoPE Architecture & Stage 14/15/16 Causal Ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.95), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Clean v2.1 Architecture Schematic
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.2)
    ax1.axis("off")
    ax1.set_title("(A) Helical M-RoPE v2.1: 2-Ch Key-Bias + 2 NoPE", pad=6)

    def box(x, y, w, h, title, body, fc, ec, title_col="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                           fc=fc, ec=ec, lw=1.15)
        ax1.add_patch(p)
        ax1.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                 fontsize=7.0, fontweight="bold", color=title_col)
        ax1.text(x + w / 2, y + (h - 0.42) / 2, body, ha="center", va="center",
                 fontsize=5.85, color="#1E293B", linespacing=1.28)

    box(0.15, 4.45, 9.70, 1.48,
        "1. Strictly Raster-Causal Patch EMA (0.000000 future-patch leak)",
        "Prior-frame EMA:  $S_{f,p,k} = \\gamma_k S_{f-1,p,k} + (1{-}\\gamma_k) u_{f,p,k}$   ($S_{-1}{=}0$)\n"
        "Pre-$\\tanh$ clock:  $g_{f,k} = \\varepsilon_k^{\\,\\mathrm{fl}} + (1{-}\\varepsilon_k^{\\,\\mathrm{fl}})\\tanh\\!(\\kappa_k\\,\\frac{1}{P}\\sum_p \\mathrm{ReLU}(\\nu_{f,p,k}-\\tau_k))$;  $C_{f,k} = \\sum_{t<f} g_{t,k}$",
        "#F8FAFC", "#64748B")

    box(0.15, 2.25, 5.55, 1.85,
        "2a. Archive KV Groups ($h_k \\in \\{0, 1\\}$, $\\lambda{=}0$)",
        "Rot. $(6,12,12)$ / $(22,20,20)$ + 2 NoPE dims\n"
        "2-ch tail $[d_h{-}2:d_h]$: $q_{\\mathrm{tail}}{=}[s,s]$, $k_{\\mathrm{tail}}{=}[b_{\\mathrm{hi}},b_{\\mathrm{lo}}]$\n"
        "$b_{n,k}=\\log(g_{n,k}+\\varepsilon)$ ($\\varepsilon:50{\\to}10^{-4}$); 0 dead $Q$",
        "#ECFDF5", C_TEAL, C_TEAL)

    box(6.00, 2.25, 3.85, 1.85,
        "2b. Local Rulers ($h_k \\in \\{2, 3\\}$)",
        "$h_k{=}2$: $W{=}4$-frame window\n"
        "$h_k{=}3$: $W{=}2$-frame window\n"
        "Fixed $O(1)$ buffer ($WP$ slots)\n"
        "Fused FlexAttention train",
        "#EFF6FF", C_BLUE, C_BLUE)

    box(0.15, 0.22, 5.55, 1.65,
        "3a. Zero-Mask In-Place Compaction",
        "Evict $g_{n,k} \\leq \\tau$ ($W_{\\mathrm{prot}}{=}0$; frame 0 kept)\n"
        "Ragged gaps: $k[{-}2]{=}-2048.0$ ($-724$ nats)\n"
        "KL $0.0003$, $\\alpha_{\\mathrm{p95}}{=}0.0115$, 100% CG parity",
        "#FFF7ED", C_ORANGE, "#9A3412")

    box(6.00, 0.22, 3.85, 1.65,
        "3b. Unmodified FlashAttn",
        "Write-once immutable KV cache\n"
        "Zero custom attention kernels\n"
        "Zero $O(T^2)$ mask at decode\n"
        "197M 65.5k: 0 clamps, 3.9x VRAM",
        "#F0FDFA", C_EMERALD, "#065F46")

    for (x0, y0, x1, y1) in [(2.9, 4.45, 2.9, 4.12), (7.9, 4.45, 7.9, 4.12),
                              (2.9, 2.25, 2.9, 1.89), (7.9, 2.25, 7.9, 1.89),
                              (5.72, 1.05, 5.98, 1.05)]:
        ax1.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1))

    # Panel B: Causal progression across 4-ch (1,1,1) -> 4-ch (1,0,1) -> v2.0 (7,12,12) -> v2.1 (6,12,12)+2NoPE
    arms = [
        "M-RoPE\n(2-tier)",
        "4-ch (1,1,1)\n$\\lambda>0$",
        "4-ch (1,0,1)\n$\\lambda=0$",
        "v2.0 2-ch\n(7,12,12)",
        "v2.1 2-ch\n+2 NoPE",
    ]
    dist_only = [4.270, 3.685, 3.628, 3.702, 3.658]
    swap_ev = [0.655, 1.478, 1.711, 1.401, 1.579]
    alpha_p95 = [None, 0.0163, 0.0134, 0.0149, 0.0115]

    xs = np.arange(len(arms))
    w = 0.36
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    b1 = ax2.bar(xs - w / 2, dist_only, w, color=[C_SLATE, C_BLUE, C_EMERALD, C_ORANGE, C_TEAL],
                 alpha=0.88, edgecolor="white", label="144f DistOnly NLL ($\\downarrow$)")
    b2 = ax2_r.bar(xs + w / 2, swap_ev, w, color=[C_SLATE, C_BLUE, C_EMERALD, C_ORANGE, C_TEAL],
                   alpha=0.45, hatch="//", edgecolor="#0F172A", lw=0.7, label="Evicted Swap128 ($\\uparrow$, $\\tau{=}.005$)")

    for i, (d_v, s_v) in enumerate(zip(dist_only, swap_ev)):
        ax2.text(xs[i] - w / 2, d_v + 0.025, f"{d_v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        ax2_r.text(xs[i] + w / 2, s_v + 0.03, f"+{s_v:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0F172A")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(arms, fontsize=7.0)
    ax2.set_ylim(3.35, 4.72)
    ax2_r.set_ylim(0.0, 2.38)
    ax2.set_ylabel("Pure DistOnly NLL (nats $\\downarrow$)", color="#0F172A")
    ax2_r.set_ylabel("Swap128 Log-Odds Shift $\\Delta_{\\mathrm{swap}}$ ($\\uparrow$)", color="#334155")
    ax2.set_title("(B) Reclaimed Channels: 2 NoPE vs. 7th $T$-Plane (3s)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.4, frameon=True, framealpha=0.96)
    ax2.text(0.02, 0.97, "H16-A1 & H16-A2 PASS:\n+2 NoPE cuts DistOnly -0.045,\nlifts Swap128 +0.18, 0/96 frz,\n$\\alpha_{\\mathrm{p95}}{=}0.0115$ (tightest)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.0, color=C_TEAL, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5", ec=C_TEAL, lw=0.75))

    fig.savefig(FIG_DIR / "fig_v21_arch_and_stage16.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_v21_arch_and_stage16.pdf'}")


def make_fig2_dedup_compressed_and_cmd() -> None:
    """Fig. 2: Stage 15A Compressed-t_pos Frame-Dedup Frontier + Stage 14C Command Transfer."""
    s15a = json.loads((RESULTS / "stage15a_dedup_compressed_3seed.json").read_text())["configs_mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.65))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Active 144f Overall NLL vs DistOnly under Uncompressed vs Compressed Full-Stream Frame Dedup
    order = ["exact_frame_skip", "percept_dino_cos_0p015", "percept_dino_cos_0p035",
             "percept_l1_0p015", "percept_l1_0p025", "vq_frac_0p20", "percept_l1_0p040", "vq_frac_0p45"]
    kv = [s15a[k]["uncompressed_t_pos"]["live_kv_pct"] for k in order]
    ov_un = [s15a[k]["uncompressed_t_pos"]["f144_ov"] for k in order]
    ov_fs = [s15a[k]["compressed_t_pos_full_stream"]["f144_ov"] for k in order]
    do_un = [s15a[k]["uncompressed_t_pos"]["distant_only_reexp"] for k in order]
    do_ar = [s15a[k]["compressed_t_pos_archive_evict"]["distant_only_reexp"] for k in order]
    do_fs = [s15a[k]["compressed_t_pos_full_stream"]["distant_only_reexp"] for k in order]

    ax1.plot(kv, do_un, color=C_SLATE, marker="o", ls="--", lw=1.6, ms=4.5, label="Dedup Uncomp. $t_{\\mathrm{pos}}$ (DistOnly)")
    ax1.plot(kv, do_ar, color=C_PURPLE, marker="^", ls=":", lw=1.6, ms=4.8, label="Dedup Comp. Arch-Only (DistOnly)")
    ax1.plot(kv, do_fs, color=C_RED, marker="s", ls="-", lw=1.8, ms=4.8, label="Dedup Comp. Full-Stream (DistOnly)")

    # Plot Patch-Level Pareto points
    ax1.scatter([13.0], [3.695], color=C_BLUE, marker="D", s=55, zorder=5, label="4-ch (1,1,1) $\\tau{=}.005$ (Ov 1.12)")
    ax1.scatter([13.1], [3.633], color=C_EMERALD, marker="*", s=95, zorder=5, label="4-ch (1,0,1) $\\tau{=}.005$ (Ov 1.13)")
    ax1.scatter([13.8], [3.664], color=C_TEAL, marker="P", s=75, zorder=6, label="v2.1 2-ch+2NoPE $\\tau{=}.005$ (Ov 1.14)")
    ax1.scatter([10.6], [4.586], color=C_AMBER, marker="v", s=55, zorder=5, label="M-RoPE + Sink(2)+W(22)")

    ax1.annotate("Full-stream VQFrac 0.45:\n144f Ov explodes 1.18$\\to$1.74!",
                 xy=(12.46, 3.9286), xytext=(22.0, 3.80), fontsize=6.4, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=C_RED, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))

    ax1.set_xlabel("Active 144f Live KV Cache (%) $\\downarrow$")
    ax1.set_ylabel("Pure DistOnly Re-Exposure NLL (nats $\\downarrow$)")
    ax1.set_xlim(7, 54)
    ax1.set_ylim(3.52, 5.05)
    ax1.set_title("(A) Compressed-$t_{\\mathrm{pos}}$ Frame Dedup vs. Patch Evict (3s)")
    ax1.legend(loc="upper right", fontsize=6.1, frameon=True, framealpha=0.95)

    # Panel B: Command-Conditioned Transfer (Stage 14C) + Moving Wrist-Cam (berkeley_rpt)
    cats = ["Realized\nExactP64", "Command\nExactP64", "Realized\nNatPause", "Command\nNatPause"]
    mrope = [135.3, 136.4, 89.8, 94.0]
    sinkw = [123.7, 128.4, 90.8, 97.6]
    jac = [102.4, 107.1, 78.8, 80.0]
    xs = np.arange(len(cats))
    w = 0.25
    ax2.bar(xs - w, mrope, w, color=C_SLATE, label="M-RoPE (2-tier, 51.6% KV)")
    ax2.bar(xs, sinkw, w, color=C_AMBER, label="M-RoPE + Sink+W (10.6% KV)")
    ax2.bar(xs + w, jac, w, color=C_TEAL, label="EventEvict ($\\tau{=}.005$, 6.5-12.3% KV)")

    ax2.text(xs[0] - w, mrope[0] + 2, "60/96", ha="center", fontsize=6.3, color=C_RED, fontweight="bold")
    ax2.text(xs[0] + w, jac[0] + 2, "0/96", ha="center", fontsize=6.3, color=C_TEAL, fontweight="bold")
    ax2.text(xs[1] - w, mrope[1] + 2, "67/96", ha="center", fontsize=6.3, color=C_RED, fontweight="bold")
    ax2.text(xs[1] + w, jac[1] + 2, "0/96", ha="center", fontsize=6.3, color=C_TEAL, fontweight="bold")
    ax2.text(xs[3] + w, jac[3] + 2.5, "+6.7pp\nacc60", ha="center", fontsize=6.0, color=C_TEAL, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(cats, fontsize=7.6)
    ax2.set_ylim(55, 174)
    ax2.set_ylabel("K400 R(2+1)D-18 FVD ($\\downarrow$, 3 seeds)")
    ax2.set_title("(B) Realized-State vs. Command-Conditioned Rollouts")
    ax2.legend(loc="upper left", fontsize=6.2, frameon=True, framealpha=0.95)
    ax2.text(0.98, 0.96, "Moving Wrist-Cam (berkeley_rpt, 3s):\nEvicted 13.4% KV = 22.74 dB\nvs. M-RoPE 20.66 dB (+2.07 dB)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.1, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#94A3B8", lw=0.7))

    fig.savefig(FIG_DIR / "fig_v21_dedup_and_cmd.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_v21_dedup_and_cmd.pdf'}")


if __name__ == "__main__":
    make_fig1_v21_arch_and_channel_ablation()
    make_fig2_dedup_compressed_and_cmd()
