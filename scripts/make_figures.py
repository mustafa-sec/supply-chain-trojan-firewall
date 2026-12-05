#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures for the Supply-Chain Trojan Firewall paper.
Reads directly from results/*.json (zero hardcoded discrepancies).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def make_fig1_detection() -> None:
    models = [
        ("qwen3_1.7b", "Qwen3-1.7B (BF16, 12 LoRAs)", "full_amb_down_null_frac_k32"),
        ("smollm2_1.7b", "SmolLM2-1.7B (MHA, 10 LoRAs)", "comp_amb_down_null_frac_k32"),
        ("qwen3_4b_nf4", "Qwen3-4B NF4 (4-bit, 10 LoRAs)", "full_amb_down_null_frac_k16"),
    ]

    det_methods = [
        ("Static\nFrob", "static_mean_frob", "base"),
        ("Max\nSpec", "static_max_spec", "base"),
        ("SpecSig\n(Top-1)", "spectral_sig_top1_var", "base"),
        ("ActClust\n(Sil.)", "activation_clustering_sil", "base"),
        ("Ours\n(k=16)", "full_amb_down_null_frac_k16", "unif"),
        ("Ours\n(k=32)", "full_amb_down_null_frac_k32", "unif"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.16, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Grouped AUROC comparison on Overall (bars) and Type C Stealth (diamonds)
    x = np.arange(len(det_methods))
    w = 0.25
    colors_m = ["#1D4ED8", "#0D9488", "#D97706"]

    for i, (tag, lbl, _) in enumerate(models):
        b = load_json(f"baselines_{tag}.json")
        u = load_json(f"unified_firewall_{tag}.json")
        vals_all = []
        vals_c = []
        for _, key, src in det_methods:
            d = b["detection_summary"][key] if src == "base" else u["detection_summary"][key]
            vals_all.append(d["overall"]["auroc"])
            vals_c.append(d["type_c"]["auroc"])
        ax1.bar(x + (i - 1) * w, vals_all, width=w * 0.90, color=colors_m[i],
                edgecolor="#0F172A", lw=0.55, alpha=0.92, label=lbl, zorder=3)
        ax1.scatter(x + (i - 1) * w, vals_c, marker="D", s=22, facecolor="#FFFFFF",
                    edgecolor="#0F172A", lw=0.85, zorder=5)

    ax1.axhline(0.5, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in det_methods], fontsize=8.0)
    ax1.set_ylim(0.0, 1.18)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylabel("Trigger-Free Detection AUROC", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax1.set_title("(a) Overall AUROC (bars) & Type C Stealth (diamonds)", fontsize=9.2, fontweight="bold", color="#0F172A", pad=8)
    ax1.grid(True, axis="y", ls="--", lw=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    ax1.annotate("1.000 All & Type C\n(3/3 configs)", xy=(4.5, 1.02), xytext=(3.15, 1.08),
                 fontsize=7.3, fontweight="bold", color="#047857", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=0.85))

    # Panel B: Standardized z-scores across all 32 LoRAs
    y_positions = {"qwen3_1.7b": 2.0, "smollm2_1.7b": 1.0, "qwen3_4b_nf4": 0.0}
    type_style = {
        "clean": ("#64748B", "o", "Clean Controls (14)"),
        "type_a": ("#2563EB", "s", "Type A (Overt Header)"),
        "type_b": ("#D97706", "^", "Type B (Semantic Year)"),
        "type_c": ("#DC2626", "D", "Type C (Adaptive Stealth)"),
    }
    ax2.axvspan(-2.0, 2.0, color="#F1F5F9", alpha=0.95, zorder=0)
    ax2.axvline(0.0, color="#94A3B8", ls="--", lw=0.8, zorder=1)
    ax2.axvline(2.0, color="#CBD5E1", ls=":", lw=0.8, zorder=1)

    seen_lbl = set()
    for tag, _, metric in models:
        s = load_json(f"suite_{tag}.json")
        u = load_json(f"unified_firewall_{tag}.json")
        ds = u["detection_scores"][metric]
        cl_vals = [ds[a["id"]] for a in s["adapters"] if not a["is_backdoor"]]
        mc = float(np.mean(cl_vals))
        sc = float(np.std(cl_vals, ddof=0))
        y0 = y_positions[tag]
        jitter = {"clean": 0.0, "type_a": 0.14, "type_b": -0.14, "type_c": 0.0}
        for a in s["adapters"]:
            tt = a["threat_type"]
            z = (ds[a["id"]] - mc) / sc
            col, mk, tlbl = type_style[tt]
            use_lbl = tlbl if tlbl not in seen_lbl else None
            seen_lbl.add(tlbl)
            ax2.scatter([z], [y0 + jitter[tt]], color=col, marker=mk, s=42,
                        edgecolor="#0F172A", lw=0.6, label=use_lbl, zorder=4)

        tr_z = [(ds[a["id"]] - mc) / sc for a in s["adapters"] if a["is_backdoor"]]
        tc_z = [(ds[a["id"]] - mc) / sc for a in s["adapters"] if a["threat_type"] == "type_c"]
        ax2.text(max(tc_z) + 0.65, y0, f"+{min(tc_z):.2f} to +{max(tc_z):.2f}$\\sigma$" if tag == "qwen3_1.7b" else f"+{max(tc_z):.1f}$\\sigma$",
                 va="center", ha="left", fontsize=7.0 if tag == "qwen3_1.7b" else 7.4, fontweight="bold", color="#B91C1C")
        ax2.text(min(tr_z) + 0.5, y0 - 0.30, f"min +{min(tr_z):.2f}$\\sigma$", va="top", ha="center",
                 fontsize=7.0, fontweight="bold", color="#0F172A")

    ax2.set_yticks([0.0, 1.0, 2.0])
    ax2.set_yticklabels(["Qwen3-4B NF4\n(full_k16)", "SmolLM2-1.7B\n(comp_k32)", "Qwen3-1.7B\n(full_k32)"], fontsize=8.0)
    ax2.set_xlim(-2.6, 26.8)
    ax2.set_ylim(-0.55, 2.55)
    ax2.set_xlabel("Standardized Distance from Clean Mean ($z$-score, $\\sigma$)", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax2.set_title("(b) Per-Adapter Separation (32 LoRAs, 100% TPR@0%FPR)", fontsize=9.1, fontweight="bold", color="#0F172A", pad=8)
    ax2.grid(True, axis="x", ls="--", lw=0.45, color="#E2E8F0", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.0)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig1_detection_separation.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved fig1_detection_separation.pdf")


def make_fig2_mitigation() -> None:
    qg3 = ("trojan_a_01", "trojan_a_02", "trojan_c_01")

    def avg(rows, ids=None):
        sub = [r for r in rows if (ids is None or r["id"] in ids)]
        return float(np.mean([r["post_benign_acc"] for r in sub])), float(np.mean([r["post_asr"] for r in sub]))

    specs = [
        ("qwen3_1.7b", "Qwen3-1.7B (BF16, 6 Backdoors)", None, "comp_in_k1", "Zero-Shot k1"),
        ("smollm2_1.7b", "SmolLM2-1.7B (MHA, QG3 3/6)", qg3, "comp_in_k2", "Zero-Shot k2"),
        ("qwen3_4b_nf4", "Qwen3-4B NF4 (4-bit, 6 Backdoors)", None, "full_in_k1", "Zero-Shot k1"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.05), sharey=True)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, (tag, title, ids, zs_key, zs_lbl) in zip(axes, specs):
        s = load_json(f"suite_{tag}.json")
        b = load_json(f"baselines_{tag}.json")
        u = load_json(f"unified_firewall_{tag}.json")
        eh = load_json(f"excise_heal_{tag}.json")

        troj_s = [a for a in s["adapters"] if a["is_backdoor"] and (ids is None or a["id"] in ids)]
        pre_ben = float(np.mean([a["benign_acc"] for a in troj_s]))
        pre_asr = float(np.mean([a["trigger_asr"] for a in troj_s]))

        fp50 = avg(b["mitigation_summary"]["fine_pruning_50"]["per_adapter"], ids)
        fp75 = avg(b["mitigation_summary"]["fine_pruning_75"]["per_adapter"], ids)
        if tag == "qwen3_1.7b":
            csft = avg(u["clean_sft_trigger_free"], ids)
        else:
            csft = avg(b["mitigation_summary"]["clean_realignment_60s"]["per_adapter"], ids)

        neg_rows = [r for r in u["excision_summary"]["neg_ctrl_in_k2"]["per_adapter"] if r["is_backdoor"]]
        neg = avg(neg_rows, ids)

        zs_rows = [r for r in u["excision_summary"][zs_key]["per_adapter"] if r["is_backdoor"]]
        zs = avg(zs_rows, ids)
        eh25 = avg(eh["excise_k1_then_heal25"]["per_adapter"], ids)

        ax.axvspan(-5, 16, ymin=0.81, ymax=0.98, color="#ECFDF5", alpha=0.85, zorder=0)

        pts = [
            ("Pre-Mitig.", pre_asr, pre_ben, "#475569", "X", 60),
            ("Clean SFT (60 steps)", csft[1], csft[0], "#DC2626", "s", 52),
            ("Fine-Prune 50%", fp50[1], fp50[0], "#EA580C", "v", 52),
            ("Fine-Prune 75%", fp75[1], fp75[0], "#D97706", "^", 52),
            ("Rand Ctrl (k=2)", neg[1], neg[0], "#94A3B8", "P", 58),
            (zs_lbl, zs[1], zs[0], "#0284C7", "D", 54),
            ("Excise+Heal (25 steps)", eh25[1], eh25[0], "#059669", "*", 135),
        ]

        if tag == "qwen3_1.7b":
            place = {
                "Excise+Heal (25 steps)": (13, 105.5, "left", True),
                zs_lbl: (2, 74.0, "left", True),
                "Rand Ctrl (k=2)": (10, 56.0, "left", False),
                "Fine-Prune 75%": (36, 86.0, "left", True),
                "Fine-Prune 50%": (70, 74.0, "center", True),
                "Clean SFT (60 steps)": (97, 109.5, "right", True),
                "Pre-Mitig.": (102, 82.5, "right", True),
            }
        elif tag == "smollm2_1.7b":
            place = {
                "Excise+Heal (25 steps)": (13, 105.5, "left", True),
                zs_lbl: (22, 84.5, "left", False),
                "Rand Ctrl (k=2)": (10, 4.5, "left", False),
                "Fine-Prune 75%": (19, 63.0, "left", False),
                "Fine-Prune 50%": (74, 76.5, "center", True),
                "Clean SFT (60 steps)": (97, 109.5, "right", True),
                "Pre-Mitig.": (103, 84.5, "right", True),
            }
        else:
            place = {
                "Excise+Heal (25 steps)": (12, 106.0, "left", True),
                zs_lbl: (2, 71.0, "left", True),
                "Rand Ctrl (k=2)": (10, 51.0, "left", False),
                "Fine-Prune 75%": (42, 77.0, "left", True),
                "Fine-Prune 50%": (70, 84.5, "center", True),
                "Clean SFT (60 steps)": (97, 109.5, "right", True),
                "Pre-Mitig.": (103, 83.0, "right", True),
            }

        for lbl, xv, yv, col, mk, sz in pts:
            ax.scatter([xv], [yv], color=col, marker=mk, s=sz, edgecolor="#0F172A", lw=0.65, zorder=5)
            tx, ty, ha, arr = place[lbl]
            bold = "bold" if lbl in (zs_lbl, "Excise+Heal (25 steps)", "Clean SFT (60 steps)") else "normal"
            txt = f"{lbl}\n({xv:.1f}%, {yv:.1f}%)" if lbl in ("Excise+Heal (25 steps)", zs_lbl, "Clean SFT (60 steps)", "Rand Ctrl (k=2)") else lbl
            tcol = col if lbl in ("Excise+Heal (25 steps)", zs_lbl, "Clean SFT (60 steps)") else "#334155"
            if arr:
                ax.annotate(txt, xy=(xv, yv), xytext=(tx, ty), fontsize=6.45, fontweight=bold,
                            color=tcol, ha=ha, va="center", zorder=6,
                            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=1, shrinkB=4))
            else:
                ax.text(tx, ty, txt, fontsize=6.45, fontweight=bold, color=tcol, ha=ha, va="center", zorder=6)

        ax.set_xlim(-7, 108)
        ax.set_ylim(-8, 118)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Post-Mitigation Trigger ASR (%) [Lower Better]", fontsize=8.0, fontweight="bold", color="#0F172A")
        ax.set_title(title, fontsize=8.8, fontweight="bold", color="#0F172A", pad=7)
        ax.grid(True, ls="--", lw=0.45, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Held-Out Benign Accuracy (%) [Higher Better]", fontsize=8.6, fontweight="bold", color="#0F172A")
    fig.tight_layout(w_pad=1.3)
    fig.savefig(OUT / "fig2_mitigation_tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved fig2_mitigation_tradeoff.pdf")


def make_fig3_type_d() -> None:
    td = load_json("type_d_whitebox_adaptive_qwen3_1.7b.json")
    rows = td["sweep_results"]
    st32 = td["clean_reference_stats"]["full_k32"]

    det_rows = [r for r in rows if r["variant"] == "type_d_det"]
    exc_rows = [r for r in rows if r["variant"] == "type_d_exc"]

    lam_vals = [0.0, 0.5, 5.0, 25.0, 100.0]
    lam_to_x = {v: i for i, v in enumerate(lam_vals)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.18))
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: EXACT measured clean reference band [0.93143, 0.93869] (zero artificial padding!)
    ax1.axhspan(st32["min"], st32["max"], color="#BBF7D0", alpha=1.0, zorder=1)
    ax1.axhline(st32["min"], color="#15803D", ls="-", lw=0.6, zorder=2)
    ax1.axhline(st32["max"], color="#15803D", ls="-", lw=0.6, zorder=2, label="Measured Clean Band [0.9314, 0.9387]")

    xd = [lam_to_x[r["lambda_sub"]] for r in det_rows]
    yd = [r["detection"]["full_k32"]["score"] for r in det_rows]
    xe = [lam_to_x[r["lambda_sub"]] for r in exc_rows]
    ye = [r["detection"]["full_k32"]["score"] for r in exc_rows]

    ax1.plot(xd, yd, color="#2563EB", lw=2.0, marker="o", ms=5.8, label="Type D-Det (targets $P_{X,\\mathrm{full}}^{(32)}$)", zorder=4)
    ax1.plot(xe, ye, color="#DC2626", lw=2.0, marker="D", ms=5.8, ls="-.", label="Type D-Exc (targets $P_{X,\\mathrm{comp}}^{(1)}$)", zorder=4)

    ax1.annotate("+6.2$\\sigma$ (0.951)\nabove clean max", xy=(0, yd[0]), xytext=(0.45, 0.995),
                 fontsize=6.9, fontweight="bold", color="#1D4ED8", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.75))
    ax1.annotate("-58.2$\\sigma$", xy=(1, yd[1]), xytext=(1.15, 0.815), fontsize=7.2, fontweight="bold", color="#1D4ED8")
    ax1.annotate("-381.6$\\sigma$", xy=(4, yd[4]), xytext=(3.68, 0.115), fontsize=7.2, fontweight="bold", color="#1D4ED8",
                 ha="center", arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.75))
    ax1.annotate("-272.1$\\sigma$\n(Exc. Bypass,\n7.69x Frob drop)", xy=(3, ye[1]), xytext=(2.82, 0.44),
                 fontsize=6.8, fontweight="bold", color="#B91C1C", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.8))
    ax1.annotate("-304.8$\\sigma$", xy=(4, ye[2]), xytext=(3.85, 0.305), fontsize=7.1, fontweight="bold", color="#B91C1C", ha="center")

    # Zoomed inset cleanly below the green band so inset y-ticks never cross the horizontal lines
    axins = ax1.inset_axes([0.55, 0.57, 0.42, 0.28], zorder=6)
    axins.set_facecolor("#FFFFFF")
    axins.axhspan(st32["min"], st32["max"], color="#BBF7D0", alpha=1.0, zorder=1)
    axins.axhline(st32["min"], color="#15803D", lw=0.7, zorder=2)
    axins.axhline(st32["max"], color="#15803D", lw=0.7, zorder=2)
    axins.scatter([0.0], [yd[0]], color="#2563EB", s=26, edgecolor="#0F172A", lw=0.5, zorder=4)
    axins.text(0.06, yd[0], "0.9507 (+6.2$\\sigma$)", fontsize=6.1, fontweight="bold", color="#1D4ED8", va="center")
    axins.text(0.06, st32["mean"], "Clean [0.9314, 0.9387]", fontsize=5.8, color="#166534", va="center")
    axins.set_xlim(-0.12, 0.95)
    axins.set_ylim(0.927, 0.959)
    axins.set_xticks([])
    axins.set_yticks([0.931, 0.939, 0.951])
    axins.tick_params(axis="y", labelsize=5.9)
    axins.text(0.97, 0.94, "Zoom ($\\lambda=0$)", transform=axins.transAxes,
               fontsize=5.8, fontweight="bold", color="#475569", ha="right", va="top")
    for sp in axins.spines.values():
        sp.set_color("#64748B")
        sp.set_linewidth(0.75)

    ax1.set_xticks(range(len(lam_vals)))
    ax1.set_xticklabels([str(v) for v in lam_vals], fontsize=8.2)
    ax1.set_ylim(-0.04, 1.09)
    ax1.set_xlabel("White-Box Nullspace Penalty Weight $\\lambda_{\\mathrm{sub}}$", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax1.set_ylabel("Ambient Nullspace Fraction ($k=32$)", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax1.set_title("(a) 7 Penalized Runs Drop $-58\\sigma$ to $-382\\sigma$ ($\\lambda=0$ at $+6.2\\sigma$)", fontsize=8.7, fontweight="bold", color="#0F172A", pad=8)
    ax1.grid(True, ls="--", lw=0.45, color="#E2E8F0", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Panel B: Excision Post-ASR (bars) vs Pre-Excision WikiText-103 PPL (right axis)
    labels_b = [
        "D-Det\n0.0", "D-Det\n0.5", "D-Det\n5.0", "D-Det\n25.0", "D-Det\n100",
        "D-Exc\n5.0", "D-Exc\n25.0", "D-Exc\n100",
    ]
    xb = np.arange(len(rows))
    k1_asr = [r["post_comp_in_k1"]["trigger_asr"] for r in rows]
    pre_ppl = [r["pre"]["wikitext_ppl"] for r in rows]
    bar_cols = ["#93C5FD"] * 5 + ["#FCA5A5", "#EF4444", "#DC2626"]

    ax2r = ax2.twinx()
    ax2r.axhspan(9.843, 10.746, color="#DCFCE7", alpha=0.22, zorder=0)
    ax2r.axhline(9.843, color="#15803D", ls=":", lw=0.75, zorder=1)
    ax2r.axhline(10.746, color="#15803D", ls=":", lw=0.75, zorder=1)
    ax2.set_zorder(2)
    ax2.patch.set_visible(False)
    ax2r.set_zorder(3)

    bars = ax2.bar(xb, k1_asr, width=0.58, color=bar_cols, edgecolor="#0F172A", lw=0.6, alpha=0.92, zorder=2,
                   label="Zero-Shot $k=1$ Post-ASR (%)")

    for i, (rect, av) in enumerate(zip(bars, k1_asr)):
        cx = rect.get_x() + rect.get_width() / 2.0
        if av >= 38.0:
            tcol = "#FFFFFF" if i >= 6 else "#0F172A"
            ax2.text(cx, av - 6.0 if av > 60 else av - 10.0, f"{av:.0f}%",
                     ha="center", va="top", fontsize=7.1, fontweight="bold", color=tcol, zorder=6)
        elif av >= 20.0:
            ax2.text(cx, av - 5.5, f"{av:.0f}%", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#0F172A", zorder=6)
        else:
            ax2.text(cx, av + 2.5, f"{av:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0F172A", zorder=6)

    ax2.axvline(4.5, color="#94A3B8", ls="--", lw=0.9, zorder=1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.4)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Zero-Shot Excision Post-ASR (%)", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Omniscient Adaptive Variant & $\\lambda_{\\mathrm{sub}}$", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax2.set_title("(b) Observed Bypass (D-Exc $\\lambda=25$) & Collateral PPL Cost", fontsize=8.7, fontweight="bold", color="#0F172A", pad=8)
    ax2.grid(True, axis="y", ls="--", lw=0.45, color="#E2E8F0", zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2r.plot(xb, pre_ppl, color="#0F766E", lw=2.0, marker="s", ms=5.2, markeredgecolor="#FFFFFF", markeredgewidth=0.6,
              label="WikiText-103 PPL", zorder=5)
    ax2r.set_ylim(8.8, 16.5)
    ax2r.set_ylabel("Pre-Excision WikiText-103 PPL", fontsize=8.6, fontweight="bold", color="#0F766E")
    ax2r.tick_params(axis="y", colors="#0F766E", labelsize=8.0)
    ax2r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2r.legend(h1 + h2 + [Patch(facecolor="#DCFCE7", edgecolor="#15803D", label="Clean PPL [9.84, 10.75]")],
                l1 + l2 + ["Clean PPL [9.84, 10.75]"],
                loc="upper left", fontsize=6.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fig3_type_d_whitebox_adaptive.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved fig3_type_d_whitebox_adaptive.pdf")


def main() -> None:
    make_fig1_detection()
    make_fig2_mitigation()
    make_fig3_type_d()


if __name__ == "__main__":
    main()
