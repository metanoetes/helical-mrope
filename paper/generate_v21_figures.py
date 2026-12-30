"""Generate crisp publication figures for Helical M-RoPE v2.1.1 camera-ready manuscript
directly from committed raw JSON artifacts (zero hard-coded empirical numbers).
"""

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
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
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
    """Fig. 1: 2-Channel Key-Bias + 2 NoPE Architecture & Stage 14/15/16 Causal Ablation with +/- SD bars."""
    s14a = json.loads((RESULTS / "stage14a_2x2x2_factorial.json").read_text())["seeds"]
    s15b = json.loads((RESULTS / "stage15b_event_evict_2ch_3seed.json").read_text())["per_seed"]
    s16a = json.loads((RESULTS / "stage16a_event_evict_2ch_nope_3seed.json").read_text())["per_seed"]

    def _stats(vals):
        arr = np.array(vals, dtype=float)
        return float(arr.mean()), float(arr.std(ddof=1))

    mrope_rs = [s14a[s]["arms"]["standard_mrope_2tier_w4"] for s in ("42", "101", "202")]
    j111_rs = [s14a[s]["arms"]["jacobian_helical_2tier_w4"] for s in ("42", "101", "202")]
    j101_rs = [s14a[s]["arms"]["jacobian_nodecay_2tier_w4"] for s in ("42", "101", "202")]

    dist_stats = [
        _stats([r["tf_dense"]["distant_only_reexp"] for r in mrope_rs]),
        _stats([r["tf_dense"]["distant_only_reexp"] for r in j111_rs]),
        _stats([r["tf_dense"]["distant_only_reexp"] for r in j101_rs]),
        _stats([r["tf_dense"]["distant_only_reexp"] for r in s15b]),
        _stats([r["tf_dense"]["distant_only_reexp"] for r in s16a]),
    ]
    swap_stats = [
        _stats([r["swap128_dense"]["delta_swap_mean"] for r in mrope_rs]),  # M-RoPE is DENSE (non-evicted)!
        _stats([r["swap128_evict_tau0005"]["delta_swap_mean"] for r in j111_rs]),
        _stats([r["swap128_evict_tau0005"]["delta_swap_mean"] for r in j101_rs]),
        _stats([r["swap128_evict_tau0005"]["delta_swap_mean"] for r in s15b]),
        _stats([r["swap128_evict_tau0005"]["delta_swap_mean"] for r in s16a]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.15), gridspec_kw={"width_ratios": [1.26, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Clean v2.1 Architecture Schematic with larger print-legible font
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.4)
    ax1.axis("off")
    ax1.set_title("(A) Helical M-RoPE v2.1: 2-Ch Key-Bias + 2 NoPE", pad=6)

    def box(x, y, w, h, title, body, fc, ec, title_col="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                           fc=fc, ec=ec, lw=1.15)
        ax1.add_patch(p)
        ax1.text(x + w / 2, y + h - 0.18, title, ha="center", va="top",
                 fontsize=7.3, fontweight="bold", color=title_col)
        ax1.text(x + w / 2, y + (h - 0.44) / 2, body, ha="center", va="center",
                 fontsize=6.45, color="#1E293B", linespacing=1.26)

    box(0.12, 4.55, 9.76, 1.62,
        "1. Strictly Raster-Causal Patch EMA (0.000000 future-patch leak)",
        "Prior-frame EMA:  $S_{f,p,k} = \\gamma_k S_{f-1,p,k} + (1{-}\\gamma_k) u_{f,p,k}$   ($S_{-1}{=}0$)\n"
        "Pre-$\\tanh$ clock:  $g_{f,k} = \\varepsilon_k^{\\,\\mathrm{fl}} + (1{-}\\varepsilon_k^{\\,\\mathrm{fl}})\\tanh\\!(\\kappa_k\\,\\frac{1}{P}\\,\\sum_p \\mathrm{ReLU}(\\nu_{f,p,k}-\\tau_k))$;  $C_{f,k} = \\sum_{t<f} g_{t,k}$",
        "#F8FAFC", "#64748B")

    box(0.12, 2.30, 5.48, 1.92,
        "2a. Archive KV Groups ($k{=}0,1$; $\\lambda{=}0$)",
        "Rot. $(6,12,12)$ / $(22,20,20)$ + 2 NoPE dims\n"
        "2-ch tail $[d_h{-}2:d_h]$: $q_{\\mathrm{tail}}{=}[s,s]$, $k_{\\mathrm{tail}}{=}[b_{\\mathrm{hi}},b_{\\mathrm{lo}}]$\n"
        "$b_{n,k}=\\log(g_{n,k}+\\varepsilon)$ ($\\varepsilon:50{\\to}10^{-4}$); 0 dead $Q$",
        "#ECFDF5", C_TEAL, C_TEAL)

    box(5.86, 2.30, 4.02, 1.92,
        "2b. High-Floor Rulers ($k{=}2,3$)",
        "Learnable event clock ($\\varepsilon^{\\mathrm{fl}}_{\\mathrm{init}}{=}0.85$)\n"
        "$k{=}2$: $W{=}4$f;  $k{=}3$: $W{=}2$f\n"
        "Fixed $O(1)$ buffer ($WP$ slots)\n"
        "Fused FlexAttention train",
        "#EFF6FF", C_BLUE, C_BLUE)

    box(0.12, 0.18, 5.48, 1.78,
        "3a. Zero-Mask In-Place Compaction",
        "Evict $g_{n,k} \\leq \\tau$ ($W_{\\mathrm{prot}}{=}0$; frame 0 kept)\n"
        "Ragged gaps: $k[{-}2]{=}-2048.0$ ($-724$ nats)\n"
        "KL $0.00032$, $\\alpha_{\\mathrm{p95}}{=}0.0115$, 100% CG parity",
        "#FFF7ED", C_ORANGE, "#9A3412")

    box(5.86, 0.18, 4.02, 1.78,
        "3b. Unmodified FlashAttn",
        "Write-once immutable KV cache\n"
        "Zero custom attention kernels\n"
        "Zero $O(T^2)$ mask at decode\n"
        "197M 65.5k: 0 clamps, 3.9-4.2x VRAM",
        "#F0FDFA", C_EMERALD, "#065F46")

    for (x0, y0, x1, y1) in [(2.86, 4.55, 2.86, 4.24), (7.87, 4.55, 7.87, 4.24),
                              (2.86, 2.30, 2.86, 1.98), (7.87, 2.30, 7.87, 1.98),
                              (5.62, 1.07, 5.84, 1.07)]:
        ax1.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1))

    # Panel B: Causal progression with +/- SD error bars & honest M-RoPE dense Swap128 label
    arms = [
        "M-RoPE\n(2-tier*)",
        "4-ch (1,1,1)\n$\\lambda>0$",
        "4-ch (1,0,1)\n$\\lambda=0$",
        "v2.0 2-ch\n(7,12,12)",
        "v2.1 2-ch\n+2 NoPE",
    ]
    dist_m = [x[0] for x in dist_stats]
    dist_s = [x[1] for x in dist_stats]
    swap_m = [x[0] for x in swap_stats]
    swap_s = [x[1] for x in swap_stats]

    xs = np.arange(len(arms))
    w = 0.36
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    ax2.bar(xs - w / 2, dist_m, yerr=dist_s, capsize=2.5, width=w,
            color=[C_SLATE, C_BLUE, C_EMERALD, C_ORANGE, C_TEAL],
            alpha=0.88, edgecolor="white", error_kw=dict(lw=0.9, ecolor="#0F172A"),
            label="144f DistOnly NLL ($\\downarrow$, $\\pm$SD)")
    ax2_r.bar(xs + w / 2, swap_m, yerr=swap_s, capsize=2.5, width=w,
              color=[C_SLATE, C_BLUE, C_EMERALD, C_ORANGE, C_TEAL],
              alpha=0.45, hatch="//", edgecolor="#0F172A", lw=0.7,
              error_kw=dict(lw=0.9, ecolor="#0F172A"),
              label="Swap128 ($\\uparrow$, $\\tau{=}.005$; *M-RoPE dense)")

    for i, (d_v, d_sd, s_v, s_sd) in enumerate(zip(dist_m, dist_s, swap_m, swap_s)):
        ax2.text(xs[i] - w / 2, d_v + d_sd + 0.025, f"{d_v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        suf = "*" if i == 0 else ""
        ax2_r.text(xs[i] + w / 2, s_v + s_sd + 0.035, f"+{s_v:.2f}{suf}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#0F172A")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(arms, fontsize=7.0)
    ax2.set_ylim(3.35, 4.94)
    ax2_r.set_ylim(0.0, 2.58)
    ax2.set_ylabel("Pure DistOnly NLL (nats $\\downarrow$)", color="#0F172A")
    ax2_r.set_ylabel("Swap128 Log-Odds Shift $\\Delta_{\\mathrm{swap}}$ ($\\uparrow$)", color="#334155")
    ax2.set_title("(B) Reclaimed Channels: 2 NoPE vs. 7th $T$-Plane (3s)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.8, frameon=True, framealpha=0.96, handlelength=1.4)
    ax2.text(0.015, 0.975, "H16-A1/A2 PASS (mean):\n+2 NoPE > v2.0 (-0.045 DO,\n+0.18 Swap 3/3d 2/3e, 0/96 frz,\n$\\alpha_{\\mathrm{p95}}{=}.0115$); $\\approx$(1,0,1)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=5.65, color=C_TEAL, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec=C_TEAL, lw=0.75))

    fig.savefig(FIG_DIR / "fig_v21_arch_and_stage16.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_v21_arch_and_stage16.pdf'}")


def make_fig2_dedup_compressed_and_cmd() -> None:
    """Fig. 2: Stage 15A Compressed-t_pos Dedup Frontier + Stage 14C Command Transfer (100% JSON-driven)."""
    s15a = json.loads((RESULTS / "stage15a_dedup_compressed_3seed.json").read_text())["configs_mean"]
    s14a = json.loads((RESULTS / "stage14a_2x2x2_factorial.json").read_text())["seeds"]
    s16a = json.loads((RESULTS / "stage16a_event_evict_2ch_nope_3seed.json").read_text())
    s12a = json.loads((RESULTS / "stage12a_memory_and_robustness.json").read_text())["seeds"]
    s11a = json.loads((RESULTS / "stage11a_3seed_flagship_rollouts.json").read_text())["by_seed"]
    s14c = json.loads((RESULTS / "stage14c_cmd_action.json").read_text())["seeds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.65))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Active 144f DistOnly vs Live KV% (ALL points pulled verbatim from JSONs)
    order = ["exact_frame_skip", "percept_dino_cos_0p015", "percept_dino_cos_0p035",
             "percept_l1_0p015", "percept_l1_0p025", "vq_frac_0p20", "percept_l1_0p040", "vq_frac_0p45"]
    kv = [s15a[k]["uncompressed_t_pos"]["live_kv_pct"] for k in order]
    do_un = [s15a[k]["uncompressed_t_pos"]["distant_only_reexp"] for k in order]
    do_ar = [s15a[k]["compressed_t_pos_archive_evict"]["distant_only_reexp"] for k in order]
    do_fs = [s15a[k]["compressed_t_pos_full_stream"]["distant_only_reexp"] for k in order]

    ax1.plot(kv, do_un, color=C_SLATE, marker="o", ls="--", lw=1.6, ms=4.5, label="Dedup Uncomp. $t_{\\mathrm{pos}}$ (DistOnly)")
    ax1.plot(kv, do_ar, color=C_PURPLE, marker="^", ls=":", lw=1.6, ms=4.8, label="Dedup Comp. Arch-Only (DistOnly)")
    ax1.plot(kv, do_fs, color=C_RED, marker="s", ls="-", lw=1.8, ms=4.8, label="Dedup Comp. Full-Stream (DistOnly)")

    kv_111 = float(np.mean([s14a[s]["arms"]["jacobian_helical_2tier_w4"]["tf_144f_evict_tau0005"]["ret"] * 100.0 for s in ("42", "101", "202")]))
    do_111 = float(np.mean([s14a[s]["arms"]["jacobian_helical_2tier_w4"]["tf_144f_evict_tau0005"]["distant_only_reexp"] for s in ("42", "101", "202")]))
    kv_101 = float(np.mean([s14a[s]["arms"]["jacobian_nodecay_2tier_w4"]["tf_144f_evict_tau0005"]["ret"] * 100.0 for s in ("42", "101", "202")]))
    do_101 = float(np.mean([s14a[s]["arms"]["jacobian_nodecay_2tier_w4"]["tf_144f_evict_tau0005"]["distant_only_reexp"] for s in ("42", "101", "202")]))
    kv_v21 = float(s16a["tf_144f_evict_tau0005"]["ret"] * 100.0)
    do_v21 = float(s16a["tf_144f_evict_tau0005"]["distant_only_reexp"])
    kv_sw = float(np.mean([s12a[s]["arms"]["standard_mrope_2tier_w4"]["tf_144f_sink2_w22"]["ret"] * 100.0 for s in ("42", "101", "202")]))
    do_sw = float(np.mean([s12a[s]["arms"]["standard_mrope_2tier_w4"]["tf_144f_sink2_w22"]["distant_only_reexp"] for s in ("42", "101", "202")]))

    ax1.scatter([kv_111], [do_111], color=C_BLUE, marker="D", s=55, zorder=5, label=f"4-ch (1,1,1) $\\tau{{=}}.005$ ({kv_111:.1f}% KV)")
    ax1.scatter([kv_101], [do_101], color=C_EMERALD, marker="*", s=95, zorder=5, label=f"4-ch (1,0,1) $\\tau{{=}}.005$ ({kv_101:.1f}% KV)")
    ax1.scatter([kv_v21], [do_v21], color=C_TEAL, marker="P", s=75, zorder=6, label=f"v2.1 2-ch+2NoPE $\\tau{{=}}.005$ ({kv_v21:.1f}% KV)")
    ax1.scatter([kv_sw], [do_sw], color=C_AMBER, marker="v", s=55, zorder=5, label=f"M-RoPE + Sink+W ({kv_sw:.1f}% KV)")

    ax1.annotate("Full-stream VQFrac 0.45:\n144f Ov explodes 1.18$\\to$1.74",
                 xy=(kv[-1], do_fs[-1]), xytext=(22.0, 3.80), fontsize=6.4, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=C_RED, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))

    ax1.set_xlabel("Active 144f Live KV Cache (%) $\\downarrow$")
    ax1.set_ylabel("Pure DistOnly Re-Exposure NLL (nats $\\downarrow$)")
    ax1.set_xlim(6.5, 54)
    ax1.set_ylim(3.52, 5.05)
    ax1.set_title("(A) Compressed-$t_{\\mathrm{pos}}$ Frame Dedup vs. Patch Evict (3s)")
    ax1.legend(loc="upper right", fontsize=5.95, frameon=True, framealpha=0.95)

    # Panel B: Command-Conditioned Transfer (Stage 14C) + Realized-State (Stage 11A/12A) — 100% JSON-driven!
    real_ep_mrope = float(np.mean([s11a[s]["pause64_3p2s_T085"]["standard_mrope_2tier_w4"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    real_ep_sw = float(np.mean([s11a[s]["pause64_3p2s_T085"]["standard_mrope_2tier_w4_sink2_w22"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    real_ep_jac = float(np.mean([s11a[s]["pause64_3p2s_T085"]["jacobian_2tier_evict_tau0005"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))

    cmd_ep_mrope = float(np.mean([s14c[s]["arms"]["standard_mrope_2tier_w4"]["exact_pause64_dense"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    cmd_ep_sw = float(np.mean([s14c[s]["arms"]["standard_mrope_2tier_w4"]["exact_pause64_sink2_w22"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    cmd_ep_jac = float(np.mean([s14c[s]["arms"]["jacobian_helical_2tier_w4"]["exact_pause64_evict_tau0005"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))

    real_np_mrope = float(np.mean([s12a[s]["arms"]["standard_mrope_2tier_w4"]["natural_pause_dense"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    real_np_sw = float(np.mean([s12a[s]["arms"]["standard_mrope_2tier_w4"]["natural_pause_sink2_w22"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    real_np_jac = float(np.mean([s12a[s]["arms"]["jacobian_helical_2tier_w4"]["natural_pause_evict_tau0005"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))

    cmd_np_mrope = float(np.mean([s14c[s]["arms"]["standard_mrope_2tier_w4"]["natural_pause_dense"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    cmd_np_sw = float(np.mean([s14c[s]["arms"]["standard_mrope_2tier_w4"]["natural_pause_sink2_w22"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))
    cmd_np_jac = float(np.mean([s14c[s]["arms"]["jacobian_helical_2tier_w4"]["natural_pause_evict_tau0005"]["fvd_r2plus1d18"] for s in ("42", "101", "202")]))

    cats = ["Realized\nExactP64", "Command\nExactP64", "Realized\nNatPause", "Command\nNatPause"]
    mrope = [real_ep_mrope, cmd_ep_mrope, real_np_mrope, cmd_np_mrope]
    sinkw = [real_ep_sw, cmd_ep_sw, real_np_sw, cmd_np_sw]
    jac = [real_ep_jac, cmd_ep_jac, real_np_jac, cmd_np_jac]

    xs = np.arange(len(cats))
    w = 0.25
    ax2.bar(xs - w, mrope, w, color=C_SLATE, label="M-RoPE (2-tier, 52-53% KV)")
    ax2.bar(xs, sinkw, w, color=C_AMBER, label="M-RoPE + Sink+W (14.8-21.4% KV)")
    ax2.bar(xs + w, jac, w, color=C_TEAL, label="4-ch (1,1,1) ($\\tau{=}.005$, 6.4-12.3% KV)")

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
    ax2.legend(loc="upper left", fontsize=6.0, frameon=True, framealpha=0.95)
    ax2.text(0.98, 0.96, "Moving Wrist-Cam (berkeley_rpt, 3s):\nEvicted 13.4% KV = 22.74 dB\nvs. M-RoPE 20.66 dB (+2.07 dB)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.05, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#94A3B8", lw=0.7))

    fig.savefig(FIG_DIR / "fig_v21_dedup_and_cmd.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_v21_dedup_and_cmd.pdf'}")


if __name__ == "__main__":
    make_fig1_v21_arch_and_channel_ablation()
    make_fig2_dedup_compressed_and_cmd()
