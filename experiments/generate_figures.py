"""Generate all 5 publication-grade figures (vector PDF + 300-DPI PNG) directly from results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    }
)

C = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "crimson": "#B91C1C",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#6B7280",
    "dark": "#1F2937",
    "light_bg": "#F8FAFC",
    "red_bg": "#FEF2F2",
    "blue_bg": "#EFF6FF",
    "green_bg": "#ECFDF5",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf & .png")


def make_fig1() -> None:
    """Figure 1: Conceptual Failure Regimes of ASFMs & 2-Module Architecture-Agnostic Framework."""
    fig, ax = plt.subplots(figsize=(9.8, 3.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c=C["dark"], fs_t=7.8, fs_b=6.7):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.25
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=fs_b, color=C["dark"], linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=C["dark"], lw=1.5):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=lw))

    ax.text(50, 46.5, "Existing Autoregressive Set Foundation Model (ASFM) Inference: Three Structural Failure Modes",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["vermilion"])

    box(0.8, 30.2, 30.5, 13.8, "1. Step-1 Rank-Shadowing",
        "One-step logits ($m=1$) fail when\nupstream drivers mask tail items or\nstep-0 sign saturates ($p_0(+)\\approx 1.0$).",
        C["red_bg"], C["vermilion"], title_c=C["vermilion"])

    box(34.7, 30.2, 30.5, 13.8, "2. Truncation & Wrong-Sign Drift",
        "Sampling $K \\ll V$ tokens leaves $>95\\%$\nunvisited; $\\sim$1.5K-tok rollouts emit\n28–51% wrong signs (5–90$\\times$ slower).",
        C["red_bg"], C["vermilion"], title_c=C["vermilion"])

    box(68.7, 30.2, 30.5, 13.8, "3. Per-Assay Readout Lock-In",
        "Dataset-specific decoder MLPs\ncannot transfer zero-shot to unseen\ncell lines, assays, or modalities.",
        C["red_bg"], C["vermilion"], title_c=C["vermilion"])

    ax.plot([0.8, 99.2], [27.3, 27.3], color="#CBD5E1", lw=1.0, ls="--")
    ax.text(50, 25.2, "Ours (Architecture-Agnostic): Short-Step Token-Occupancy De-Quantization + Control-Set FiLM",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["blue"])

    box(0.8, 1.8, 17.5, 20.6, "Frozen ASFM",
        "Any Causal LM:\n• CellGemma-E4B\n• C2S-Scale (Gemma2)\n• Qwen2.5 (NLP)\n\nSingle KV prefill",
        C["light_bg"], C["gray"], title_c=C["dark"])

    box(21.6, 1.8, 37.8, 20.6, r"Module 1: Short-Step Token Occupancy ($m \leq 32$)",
        "• Dual-branch KV-cropped ($+/-$) or Unsigned rollout\n"
        r"• Float32 sum: $O_m^{(s)}(v) = \Sigma_t\, \gamma^t S_t\, p_t(s, v)$" + "\n"
        r"• Bayesian log-odds: $\log((O_m^+(v)+\varepsilon)/(O_m^-(v)+\varepsilon))$" + "\n"
        r"• Survival weight $S_t$ mitigates post-EOS dilution" + "\n"
        r"• Greedy or $B$-trajectory Doob-compensator MC",
        C["blue_bg"], C["blue"], title_c=C["blue"], fs_t=7.1, fs_b=6.3)

    box(62.7, 1.8, 36.5, 20.6, "Module 2: Control-Set FiLM Readout",
        r"• Multi-scale occupancy features $\mathbf{X}(v) \in \mathbb{R}^{26}$" + "\n"
        r"• Unlabeled control stats $\mathbf{c}_{\mathrm{assay}} \in \mathbb{R}^{12}$" + "\n"
        "  (quantiles, sparsity, std; ZERO target labels)\n"
        r"• FiLM conditioning + Prior-Scale Norm ($\kappa = 0.35$)" + "\n"
        r"• Smooth non-negativity $\rightarrow$ dense prediction",
        C["green_bg"], C["green"], title_c=C["green"], fs_b=6.3)

    arrow(18.9, 12.1, 21.0, 12.1, C["blue"])
    arrow(60.0, 12.1, 62.1, 12.1, C["green"])

    save_fig(fig, "fig1_method_and_failure_modes")


def make_fig2() -> None:
    """Figure 2: Tier 1 Synthetic Theory (PL + Cascade) & Real CellGemma-E4B (ALL 5 splits, raw LogRatio)."""
    t1 = json.load(open(RES / "tier1_results.json"))
    n_seen = json.load(open(RES / "norman_both_genes_seen_summary.json"))
    n_unseen = json.load(open(RES / "norman_both_genes_unseen_summary.json"))
    n_one = json.load(open(RES / "norman_one_gene_seen_summary.json"))
    j_sum = json.load(open(RES / "jurkat_summary.json"))
    abl = json.load(open(RES / "reviewer_requested_ablations.json"))
    h_raw = abl["hepg2_raw_curve"]

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.75))

    # Panel A: Plackett-Luce vs temperature tau
    ax = axes[0]
    pa = t1["part_a"]
    taus = [r["tau"] for r in pa]
    ax.plot(taus, [r["oracle"] for r in pa], "--", color=C["dark"], lw=1.2, label="Oracle")
    ax.plot(taus, [r["greedy_m32_g0.95"] for r in pa], "-o", ms=3.8, color=C["blue"], lw=1.7, label="Occ (m=32)")
    ax.plot(taus, [r["mc_trunc_K500"] for r in pa], "-s", ms=3.5, color=C["orange"], lw=1.4, label="Trunc MC (K=500)")
    ax.plot(taus, [r["step1"] for r in pa], "-^", ms=3.8, color=C["vermilion"], lw=1.4, label="Step-1 (m=1)")
    ax.set_xscale("log")
    ax.set_xticks(taus)
    ax.set_xticklabels([str(t) for t in taus])
    ax.set_xlabel(r"Softmax Temperature $\tau$")
    ax.set_ylabel("Item Recovery AUROC")
    ax.set_title("(a) Plackett-Luce Sharpness")
    ax.set_ylim(0.47, 0.96)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.94, fontsize=6.0)

    # Panel B: Exact float64 Autoregressive Cascade — legend cleanly in top-left above 0.65, zero overlap!
    ax = axes[1]
    pb = t1["part_b"]
    doms = [r["dom"] for r in pb]
    ax.plot(doms, [r["oracle"] for r in pb], "--", color=C["dark"], lw=1.2, label="Oracle")
    ax.plot(doms, [r["greedy_m32"] for r in pb], "-o", ms=3.8, color=C["blue"], lw=1.7, label="Greedy Occ (m=32)")
    ax.plot(doms, [r["mc4_m32"] for r in pb], "-d", ms=3.6, color=C["green"], lw=1.4, label="MC4 Occ (m=32)")
    ax.plot(doms, [r["step1_logp"] for r in pb], "-^", ms=3.8, color=C["vermilion"], lw=1.4, label="Step-1 Logit")
    ax.plot(doms, [r["trunc_K200"] for r in pb], "-s", ms=3.4, color=C["orange"], lw=1.3, label="Trunc (K=200)")
    ax.set_xscale("log")
    ax.set_xticks(doms)
    ax.set_xticklabels([str(d) for d in doms])
    ax.set_xlabel("Upstream Cascade Dominance")
    ax.set_title("(b) Exact Float64 Cascade")
    ax.set_ylim(0.47, 1.00)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=True, framealpha=0.93, fontsize=5.3)

    # Panel C: Real CellGemma-E4B Horizon Scaling across ALL 5 SPLITS (consistent raw LogRatio, ZERO PMI mixing!)
    ax = axes[2]
    ms = [1, 4, 8, 16, 32]
    c_curves = [
        ("HepG2 Unseen (Tot, N=40)", [h_raw[f"m{m}"]["auc_tot"] for m in ms], C["green"], "-o"),
        ("Norman Seen (Tot, N=36)", [n_seen[f"lr_m{m}"]["auc_tot"] for m in ms], C["blue"], "-s"),
        ("Norman 1-Seen (Tot, N=89)", [n_one[f"lr_m{m}"]["auc_tot"] for m in ms], C["sky"], "-d"),
        ("Norman OOD (Res, N=10)", [n_unseen[f"lr_m{m}"]["auc_res"] for m in ms], C["vermilion"], "--^"),
        ("Jurkat Unseen (Res, N=40)", [j_sum[f"lr_m{m}"]["auc_res"] for m in ms], C["purple"], "--v"),
    ]
    for lbl, ys, col, fmt in c_curves:
        ax.plot(ms, ys, fmt, ms=3.5, lw=1.5, color=col, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("Rollout Horizon m")
    ax.set_ylabel("Raw LogRatio DEG AUROC")
    ax.set_title("(c) All 5 CellGemma Splits (N=215)")
    ax.set_ylim(0.51, 0.92)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=5.6)

    fig.tight_layout(w_pad=0.9)
    save_fig(fig, "fig2_theory_and_horizon_scaling")


def make_fig3() -> None:
    """Figure 3: Exact Head-to-Head vs Full 2,048-Token Official Generation (HepG2 & Jurkat)."""
    h10 = json.load(open(RES / "hepg2_matched10_headtohead.json"))
    j5 = json.load(open(RES / "jurkat_matched5_headtohead.json"))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.05))

    ax = axes[0]
    t_off = h10["official_time_s"]
    t_occ = h10["occ_time_s"]
    pts = [
        ("Prior Only", 0.5, h10["prior"]["pearson_delta"], C["gray"], "X", (8, -2), "left"),
        ("Official 2048t\n(1 draw, 28.5% WS)", t_off, h10["official_2048t"]["pearson_delta"], C["vermilion"], "s", (-10, -2), "right"),
        ("Official +SignClamp", t_off, h10["official_signclamp"]["pearson_delta"], C["orange"], "^", (8, -2), "left"),
        ("Ours Zero-Shot\nOcc (m=32)", t_occ, h10["ours_zs_occ_m32"]["pearson_delta"], C["sky"], "o", (-9, -6), "right"),
        ("Ours LOAO FiLM\n(ZERO HepG2)", t_occ * 1.04, h10["ours_loao_film_zero_hepg2"]["pearson_delta"], C["green"], "D", (-9, -12), "right"),
        ("Ours OOF FiLM", t_occ * 0.96, h10["ours_indomain_oof_film"]["pearson_delta"], C["blue"], "*", (-9, 2), "right"),
    ]
    ax.axvspan(t_off * 8, t_off * 18, color=C["vermilion"], alpha=0.09)
    ax.text(t_off * 12, 0.548, "Official\nM=10-16\n(57-91x\nslower)", ha="center", va="bottom", fontsize=6.2, color=C["vermilion"], style="italic")

    for name, tx, py, col, mk, ofs, ha in pts:
        sz = 125 if mk == "*" else 56
        ax.scatter(tx, py, s=sz, c=col, marker=mk, zorder=5, edgecolors="white", linewidths=0.7)
        txt_col = C["blue"] if col == C["sky"] else col
        ax.annotate(name, (tx, py), xytext=ofs, textcoords="offset points", ha=ha, va="center",
                    fontsize=6.4, color=txt_col, fontweight="bold" if "Ours" in name else "normal")

    ax.annotate("", xy=(t_occ, 0.703), xytext=(t_off, 0.703),
                arrowprops=dict(arrowstyle="<->", color=C["dark"], lw=1.15))
    ax.text(np.sqrt(t_occ * t_off), 0.706, "5.7x faster (1 draw)", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C["dark"])

    ax.set_xscale("log")
    ax.set_xlim(0.25, 5000)
    ax.set_ylim(0.532, 0.725)
    ax.set_xlabel("Inference Latency per Condition (s, log scale)")
    ax.set_ylabel(r"Genome-Wide Pearson $\Delta$ ($P_\Delta$)")
    ax.set_title("(a) HepG2 Matched-10 Pareto vs Official 2048t")

    ax = axes[1]
    metrics = [
        (r"$P_\Delta$", "pearson_delta", "pearson_delta"),
        (r"$r^2@20$", "r2_20", "r2_20"),
        (r"$\mathrm{AUC}_{\mathrm{tot}}$", "auc_tot", "auc_dir_total"),
        (r"$\mathrm{AUC}_{\mathrm{res}}$", "auc_res", "auc_dir_res"),
        (r"$\mathrm{PR}_{\mathrm{res}}$", "pr_res", "pr_dir_res"),
    ]
    methods = [
        ("Prior", j5["prior"], C["gray"], False),
        ("Official 2048t (191s)", j5["official_2048t"], C["vermilion"], True),
        ("Official +SignClamp", j5["official_signclamp"], C["orange"], True),
        ("Ours ZS Occ (37s, 5.2x)", j5["ours_zs_occ_m32"], C["sky"], False),
        ("Ours LOAO FiLM +SN (0 Jurkat)", j5["ours_loao_film_sn_zero_jurkat"], C["blue"], False),
    ]
    x = np.arange(len(metrics))
    w = 0.155
    for mi, (mlbl, mdict, col, use_short) in enumerate(methods):
        vals = [mdict[k_s if use_short else k_l] for _, k_s, k_l in metrics]
        ax.bar(x + (mi - 2) * w, vals, width=w, color=col, label=mlbl, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score (Higher is Better)")
    ax.set_title("(b) Jurkat Matched-5 vs Official 2048t (5.2x)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=5.8, columnspacing=0.6)

    fig.tight_layout(w_pad=1.1)
    save_fig(fig, "fig3_pareto_official_2048t")


def make_fig4() -> None:
    """Figure 4: Single-Protocol 3-Assay LOAO (+ScaleNorm on ALL 3 cell lines) & Negative Result on TTA."""
    loao = json.load(open(RES / "final_3assay_loao_and_wilcoxon.json"))["loao_3assay"]
    m3 = json.load(open(RES / "module3_tta_negative_ablation.json"))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.05))

    # Panel A: STRICTLY ONE FIXED ZERO-SHOT PROTOCOL (+ScaleNorm) across ALL 3 unseen cell lines!
    ax = axes[0]
    targets = [
        ("Norman K562\n(CRISPRa, N=89)", "Norman_K562"),
        ("Nadig HepG2\n(CRISPRi, N=40)", "Nadig_HepG2"),
        ("Nadig Jurkat\n(T-cell, N=40)", "Nadig_Jurkat"),
    ]
    x = np.arange(len(targets))
    w = 0.19
    prior_v = [loao[t[1]]["prior"]["pearson_delta"] for t in targets]
    zs_v = [loao[t[1]]["zero_shot_occ"]["pearson_delta"] for t in targets]
    nf_v = [loao[t[1]]["LOAO No-FiLM (+ScaleNorm)"]["mean"]["pearson_delta"] for t in targets]
    nf_e = [loao[t[1]]["LOAO No-FiLM (+ScaleNorm)"]["std"]["pearson_delta"] for t in targets]
    fi_v = [loao[t[1]]["LOAO Control-Set FiLM (+ScaleNorm)"]["mean"]["pearson_delta"] for t in targets]
    fi_e = [loao[t[1]]["LOAO Control-Set FiLM (+ScaleNorm)"]["std"]["pearson_delta"] for t in targets]
    ora_v = [loao[t[1]]["in_domain_oracle"]["pearson_delta"] for t in targets]

    ax.bar(x - 1.5 * w, prior_v, w, color=C["gray"], label="Prior Only")
    ax.bar(x - 0.5 * w, zs_v, w, color=C["sky"], label="Zero-Shot Occ")
    ax.bar(x + 0.5 * w, nf_v, w, yerr=nf_e, capsize=2, color=C["orange"], label="LOAO No-FiLM (+SN)")
    ax.bar(x + 1.5 * w, fi_v, w, yerr=fi_e, capsize=2, color=C["blue"], label="LOAO Control-Set FiLM (+SN)")

    for i, ov in enumerate(ora_v):
        ax.hlines(ov, i - 2.0 * w, i + 2.0 * w, colors=C["crimson"], linestyles="--", lw=1.45, label="In-Domain CV Oracle" if i == 0 else None)

    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in targets], fontsize=7.2)
    ax.set_ylim(0.40, 0.775)
    ax.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_ylabel(r"Zero-Shot Pearson $\Delta$ ($P_\Delta$)")
    ax.set_title("(a) Fixed-Protocol 3-Assay LOAO (+SN)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=5.8, columnspacing=0.6)

    # Panel B: Negative Result on Control-Cell Causal-LM TTA (exact p >= 0.078 matching Table 4!)
    ax = axes[1]
    variants = ["ple_6", "ple_12", "emb_6", "attn_6", "attn_12"]
    v_labels = ["PLE-6", "PLE-12", "Emb-6", "Attn-6", "Attn-12"]
    x2 = np.arange(len(variants))
    w2 = 0.28

    def get_deltas(ds_key):
        raw = m3[ds_key]["details"]
        zs = np.mean([r["lr"]["auc_res"] for r in raw["zero_shot"]])
        anc0 = raw["zero_shot"][0]["anchor_lr_auc"]
        d_auc, forg = [], []
        for v in variants:
            d_auc.append(np.mean([r["lr"]["auc_res"] for r in raw[v]]) - zs)
            ancs = [r["anchor_lr_auc"] for r in raw[v] if "anchor_lr_auc" in r]
            forg.append(anc0 - np.mean(ancs))
        return np.array(d_auc), np.array(forg)

    d_norm, f_norm = get_deltas("norman_unseen")
    d_hepg, f_hepg = get_deltas("hepg2_unseen")

    ax.axhline(0.0, color=C["dark"], lw=0.9)
    ax.bar(x2 - w2 / 2, d_norm * 100, w2, color=C["sky"], label=r"Norman OOD $\Delta\mathrm{AUC}_{\mathrm{res}}$ (%)")
    ax.bar(x2 + w2 / 2, d_hepg * 100, w2, color=C["blue"], label=r"HepG2 OOD $\Delta\mathrm{AUC}_{\mathrm{res}}$ (%)")
    ax.plot(x2, -0.5 * (f_norm + f_hepg) * 100, "-o", ms=4.5, lw=1.6, color=C["crimson"], label="Anchor Degradation (-Forget %)")

    ax.set_xticks(x2)
    ax.set_xticklabels(v_labels)
    ax.set_ylim(-2.65, 1.85)
    ax.set_ylabel("Change vs Zero-Shot (% AUC)")
    ax.set_title("(b) Negative Result: Control-Cell LM TTA")
    ax.text(1.8, -2.42, "LM loss drops >50% (23.8->10.6),\nzero sig. OOD gain (all p >= 0.078)", ha="center", va="bottom",
            fontsize=6.2, color=C["crimson"], bbox=dict(boxstyle="round,pad=0.25", fc=C["red_bg"], ec=C["crimson"], lw=0.7))
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.0)

    fig.tight_layout(w_pad=1.1)
    save_fig(fig, "fig4_loao_3assay_and_tta_negative")


def make_fig5() -> None:
    """Figure 5: Cross-Architecture Generalization (C2S-Scale, Qwen2.5 NLP) & Sensitivity Ablation."""
    t5 = json.load(open(RES / "tier5_cross_arch_summary.json"))
    abl = json.load(open(RES / "module1_hyperparam_ablation.json"))

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.75))

    ax = axes[0]
    c2s = t5["c2s_scale_v2"]["summary"]
    ms = [1, 4, 8, 16, 32]
    ax.plot(ms, [c2s[f"occ_p_m{m}_auc"] for m in ms], "-o", ms=3.8, lw=1.6, color=C["blue"], label="Occ AUROC")
    ax.plot(ms, [c2s[f"occ_p_m{m}_pr"] for m in ms], "-s", ms=3.6, lw=1.6, color=C["green"], label="Occ AUPRC")
    ax.plot(ms, [c2s[f"occ_p_m{m}_rho"] for m in ms], "-^", ms=3.8, lw=1.6, color=C["purple"], label=r"Occ Spearman $\rho$")
    ax.axhline(c2s["samp_auc"], ls="--", lw=1.1, color=C["blue"], alpha=0.55, label="Samp AUROC (0.50)")
    ax.axhline(c2s["samp_rho"], ls=":", lw=1.3, color=C["purple"], alpha=0.85, label=r"Samp $\rho$=0.06 (5.4x slow)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("Horizon m")
    ax.set_ylabel("Score")
    ax.set_ylim(0.02, 1.06)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_title("(a) C2S-Scale (Gemma-2 2B)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=5.3, columnspacing=0.5)

    ax = axes[1]
    eur = t5["nlp_v2"]["eurlex"]["summary"]
    goe = t5["nlp_v2"]["go_emotions"]["summary"]
    m_nlp = [1, 2, 4, 8]
    ax.plot(m_nlp, [eur[f"raw_m{m}_ndcg5"] for m in m_nlp], "--o", ms=3.6, lw=1.3, color=C["sky"], label="EUR-LEX Raw (N=15)")
    ax.plot(m_nlp, [eur[f"surv_m{m}_ndcg5"] for m in m_nlp], "-o", ms=4.0, lw=1.7, color=C["blue"], label="EUR-LEX Survival (N=15)")
    ax.plot(m_nlp, [goe[f"raw_m{m}_ndcg5"] for m in m_nlp], "--s", ms=3.4, lw=1.2, color=C["orange"], label="GoEmo Raw (N=150)")
    ax.plot(m_nlp, [goe[f"surv_m{m}_ndcg5"] for m in m_nlp], "-s", ms=3.8, lw=1.7, color=C["vermilion"], label="GoEmo Survival (N=150)")
    ax.annotate("Survival mitigates\npost-EOS (+0.058)", xy=(7.6, eur["surv_m8_ndcg5"]), xytext=(1.55, 0.285),
                fontsize=5.8, color=C["blue"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.0))
    ax.set_xscale("log", base=2)
    ax.set_xticks(m_nlp)
    ax.set_xticklabels([str(m) for m in m_nlp])
    ax.set_xlabel("Horizon m")
    ax.set_ylabel("NDCG@5")
    ax.set_ylim(0.15, 0.65)
    ax.set_title("(b) Qwen2.5-1.5B (NLP XMLC)")
    ax.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.94, fontsize=5.6)

    ax = axes[2]
    eps_keys = ["1e-12", "1e-10", "1e-08", "1e-06", "1e-04", "1e-02"]
    eps_vals = [float(k) for k in eps_keys]
    ax.plot(eps_vals, [abl["norman_one_gene (N=89)"]["eps"][k]["pr_res"] for k in eps_keys], "-o", ms=3.8, lw=1.6, color=C["blue"], label="Norman 1-Seen PR")
    ax.plot(eps_vals, [abl["nadig_hepg2 (N=40)"]["eps"][k]["pr_res"] for k in eps_keys], "-s", ms=3.6, lw=1.6, color=C["green"], label="HepG2 PR")
    ax.plot(eps_vals, [abl["nadig_jurkat (N=40)"]["eps"][k]["pr_res"] for k in eps_keys], "-^", ms=3.8, lw=1.6, color=C["purple"], label="Jurkat PR")
    ax.axvspan(1e-8, 1e-6, color=C["green"], alpha=0.14, label="Recommended [1e-8,1e-6]")
    ax.set_xscale("log")
    ax.set_xlabel(r"Pseudocount $\varepsilon$")
    ax.set_ylabel(r"Residual DEG $\mathrm{PR}_{\mathrm{res}}$")
    ax.set_ylim(0.11, 0.275)
    ax.set_title(r"(c) Bayesian $\varepsilon$-Shrinkage")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.61), frameon=True, framealpha=0.94, fontsize=5.6)

    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig5_cross_arch_and_sensitivity")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 Round-1 revised figures generated cleanly!")
