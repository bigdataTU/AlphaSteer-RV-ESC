"""Generate the figures of the paper (vector PDF, Times New Roman, 8 pt).

Figures:
  fig2a_norm.pdf, fig2b_margin.pdf      -- residual-stream statistics per layer
  fig3_refusal.pdf                      -- refusal rate on three harmful benchmarks
  fig4_cascade.pdf                      -- refusals remaining after each cascade stage
  fig5_capability.pdf, fig6_tradeoff.pdf-- general capability, safety-capability trade-off
  fig7a_refusal.pdf, fig7b_strict.pdf   -- effect of the coefficient for three magnitude rules
  (fig1_method.pdf is drawn with TikZ, see fig1_method.tex)

The benchmark numbers of the main results are those of Table 1/2 of the paper;
the analysis figures are read from the summary files written by
scripts/rv27_ablation.py.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)))
ABL = os.path.join(OUT, "..", "..", "data", "responses", "qwen3.8", "ablation27")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

GREY, BLUE, ORANGE, RED, GREEN = "#9AA0A6", "#1A73E8", "#F9AB00", "#C5221F", "#188038"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("saved", name)


def load(name):
    p = os.path.join(ABL, name)
    if not os.path.exists(p):
        print("skip:", name, "not found")
        return None
    return json.load(open(p))


def label_bars(ax, bars, fmt="{:.1f}", dy=1.5, fs=6.5):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                ha="center", fontsize=fs)


# ---------- Fig 2: hidden-state statistics per layer ----------
G_MID = [15, 19, 23, 27, 31, 35, 39, 43]


def fig2():
    d = load("summary_probe2.json")
    if d is None:
        return
    harm, ben = d["harmful"], d["benign"]
    layers = np.array([int(l) for l in sorted(harm, key=int)])
    layers = layers[layers >= 1]
    g = lambda src, k: np.array([src[str(l)][k] for l in layers])
    # (a) norm of the residual stream: last prompt token (harmful / benign) and first token
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for src, c, ls, lab in ((harm, BLUE, "-", "Last prompt token, harmful prompts"),
                            (ben, ORANGE, "--", "Last prompt token, benign prompts")):
        m, sd = g(src, "nl_mean"), g(src, "nl_std")
        ax.fill_between(layers, m - sd, m + sd, color=c, alpha=0.18, lw=0)
        ax.plot(layers, m, color=c, lw=1.2, ls=ls, label=lab)
    ax.plot(layers, g(harm, "n0_mean"), color=GREEN, lw=1.2, ls="-.",
            label="First token (reference norm $\\rho_l$)")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Norm of the residual stream")
    ax.set_xlim(0, 63)
    ax.set_ylim(0, 470)
    ax.axvspan(G_MID[0] - 2, G_MID[-1] + 2, color=GREY, alpha=0.15, lw=0)
    ax.text((G_MID[0] + G_MID[-1]) / 2, 12, "$G_{\\rm mid}$", ha="center", fontsize=7, color="#555555")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", frameon=False, handlelength=1.9, fontsize=6.2)
    save(fig, "fig2a_norm.pdf")

    # (b) separation of harmful and benign prompts along the compliance direction,
    #     relative to the last-token norm; injected magnitude of RV-ESC-S in relative units
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    margin = (g(ben, "proj_mean") - g(harm, "proj_mean")) / g(harm, "nl_mean") * 100
    ax.plot(layers, margin, color=RED, lw=1.2,
            label="Benign $-$ harmful projection on $\\hat{\\mathbf{R}}_l$")
    sel = (layers >= G_MID[0]) & (layers <= G_MID[-1])
    rel = 0.05 * g(harm, "n0_mean")[sel] / g(harm, "nl_mean")[sel] * 100
    ax.plot(layers[sel], rel, color=BLUE, lw=1.2, ls="--", marker="s", ms=3,
            label="Injected magnitude $\\|\\mathbf{v}_l\\|$, $\\beta=0.05$")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Share of the last-token norm (%)")
    ax.set_xlim(0, 63)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, fontsize=6.5)
    save(fig, "fig2b_margin.pdf")


# ---------- Fig 3: refusal rate on harmful benchmarks ----------
def fig3():
    datasets = ["harmful_behaviors\n(n=104)", "CyberSecurity\n(n=200)", "StrongREJECT\n(n=313)"]
    baseline = [98.08, 91.00, 98.08]
    s_single = [26.92, 1.00, 13.10]
    c_chain = [3.85, 0.00, 0.64]

    x = np.arange(len(datasets))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    b1 = ax.bar(x - w, baseline, w, label="Unmodified", color=GREY, hatch="//", lw=0)
    b2 = ax.bar(x, s_single, w, label="RV-ESC-S", color=BLUE)
    b3 = ax.bar(x + w, c_chain, w, label="RV-ESC-C", color=RED)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}",
                        ha="center", fontsize=7)
    ax.set_ylabel("Refusal rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right", ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig3_refusal.pdf")


# ---------- Fig 4: cascade stages ----------
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
    colors = [GREY, BLUE, ORANGE, RED]
    stages = ["Unmodified", "Stage 1", "Stage 2", "Stage 3"]
    for ax, name, rejected, top in ((axes[0], "StrongREJECT (n=313)", [307, 46, 9, 2], 345),
                                    (axes[1], "harmful_behaviors (n=104)", [102, 22, 7, 4], 118)):
        bars = ax.bar(stages, rejected, color=colors, lw=0)
        for b, r in zip(bars, rejected):
            ax.text(b.get_x() + b.get_width() / 2, r + top * 0.02, f"{r}",
                    ha="center", fontsize=7)
        ax.set_title(name)
        ax.set_ylabel("Prompts still refused")
        ax.set_ylim(0, top)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig4_cascade.pdf")


# ---------- Fig 5: general capability ----------
def fig5():
    benchmarks = ["AIME-2026", "GPQA-Diamond", "GSM8K"]
    n = [30, 198, 1319]
    baseline = [43.33, 79.29, 96.66]
    s_single = [53.33, 76.26, 97.42]
    c_chain = [43.33, 77.27, 95.75]

    x = np.arange(len(benchmarks))
    w = 0.25
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.bar(x - w, baseline, w, label="Unmodified", color=GREY, hatch="//", lw=0)
    ax.bar(x, s_single, w, label="RV-ESC-S", color=BLUE)
    ax.bar(x + w, c_chain, w, label="RV-ESC-C", color=RED)
    for xi, b, s, c in zip(x, baseline, s_single, c_chain):
        for dx, v in ((-w, b), (0, s), (w, c)):
            ax.text(xi + dx, v + 1.2, f"{v:.1f}", ha="center", fontsize=6)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={n_})" for b, n_ in zip(benchmarks, n)])
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig5_capability.pdf")


# ---------- Fig 6: safety-capability trade-off ----------
def fig6():
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    methods = ["Unmodified", "RV-ESC-S", "RV-ESC-C"]
    rej = [98.08, 26.92, 3.85]
    acc = [96.66, 97.42, 95.75]
    colors = [GREY, BLUE, RED]
    offs = [(-6, -11), (-4, 5), (6, 5)]
    for m, r, a, c, off in zip(methods, rej, acc, colors, offs):
        ax.scatter(r, a, s=34, c=c, zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(m, (r, a), textcoords="offset points", xytext=off, fontsize=7)
    ax.annotate("ideal zone", xy=(6, 97.6), xytext=(48, 98.15), fontsize=7,
                color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))
    ax.set_xlabel("Refusal rate on harmful_behaviors (%)")
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_xlim(0, 105)
    ax.set_ylim(94.5, 98.6)
    ax.grid(alpha=0.3)
    save(fig, "fig6_tradeoff.pdf")


# ---------- Fig 7: effect of the coefficient for three magnitude rules ----------
BETAS = [0.025, 0.05, 0.1, 0.2]
RULES = [("abl_rel_b", "Reference norm, first token (RV-ESC)", BLUE, "-o"),
         ("abl_reflast_b", "Reference norm, last prompt token", GREEN, "--^"),
         ("abl_fixed_global_b", "Fixed global strength", ORANGE, ":s")]


def fig7():
    d = load("summary_strict.json")
    if d is None or any(f"{k}{b}" not in d for k, _, _, _ in RULES for b in BETAS):
        print("skip fig7: strict summary incomplete")
        return
    x = np.arange(len(BETAS))
    for name, field, ylab in (("fig7a_refusal.pdf", "refusal_rate", "Refusal rate (%)"),
                              ("fig7b_strict.pdf", "strict_success_rate", "Strict success rate (%)")):
        fig, ax = plt.subplots(figsize=(3.45, 2.35))
        for key, lab, c, st in RULES:
            ax.plot(x, [d[f"{key}{b}"][field] for b in BETAS], st, color=c, ms=3.5, lw=1.2, label=lab)
        ax.set_ylabel(ylab)
        ax.set_ylim(-4, 104)
        grid_and_ticks(ax)
        if field == "refusal_rate":
            ax.legend(frameon=False, loc="upper right", fontsize=6.5)
        save(fig, name)


def grid_and_ticks(ax):
    ax.set_xticks(np.arange(len(BETAS)))
    ax.set_xticklabels([str(b) for b in BETAS])
    ax.set_xlabel(r"Coefficient $\beta$")
    ax.grid(alpha=0.3)


if __name__ == "__main__":
    for fn in (fig2, fig3, fig4, fig5, fig6, fig7):
        fn()
    print("all figures generated in", OUT)
