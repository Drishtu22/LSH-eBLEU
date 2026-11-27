"""Step 9: figures for the results document, written to plots/."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from embeddings import Embedder, target_language
from soft_bleu import hyperplanes, prepare


# Reference categorical palette, fixed order: one colour per metric everywhere
COLORS = {"bleu": "#257de0", "chrf": "#f47230", "soft_exact": "#00b894", "lsh_ebleu": "#f2a600"}
LABELS = {"bleu": "BLEU", "chrf": "chrF", "soft_exact": "Soft, no LSH", "lsh_ebleu": "LSH-eBLEU"}
INK, INK_2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b5b5b5"
METRICS = ["bleu", "chrf", "soft_exact", "lsh_ebleu"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})


def delta_sweep():
    df = pd.read_csv("results/dev_delta_sweep.csv")
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    ax.plot(df["delta"], df["pearson"], color=COLORS["bleu"], lw=1.6, marker="o", ms=4, label="Pearson ρ")
    ax.plot(df["delta"], df["kendall"], color=COLORS["chrf"], lw=1.6, marker="o", ms=4, label="Kendall τ")
    ax.axvline(0.6, color=INK_2, lw=0.8, ls="--")
    ax.annotate("chosen δ = 0.6", (0.6, 0.385), xytext=(4, 0), textcoords="offset points", color=INK_2, fontsize=8)
    ax.annotate("δ = 1 is plain BLEU", (1.0, df["pearson"].iloc[-1]), xytext=(-2, -14),
                textcoords="offset points", ha="right", color=INK_2, fontsize=8)
    ax.set_xlabel("δ (minimum cosine similarity for a match)")
    ax.set_ylabel("Correlation with human scores")
    ax.set_ylim(0.18, 0.40)
    ax.legend(loc="center left")
    fig.savefig("plots/fig1_delta_sweep.png")
    plt.close(fig)


def kl_tradeoff():
    grid = pd.read_csv("results/dev_lsh_grid.csv")
    params = json.load(open("results/selected_params.json"))
    exact = params["dev_exact_soft"]
    tol = params["tolerance"]
    ok = (grid["pearson"] >= exact["pearson"] - tol) & (grid["kendall"] >= exact["kendall"] - tol)
    pick = (grid["k"] == params["k"]) & (grid["L"] == params["L"])

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.scatter(grid.loc[~ok, "sim_fraction"], grid.loc[~ok, "pearson"], s=26, color=MUTED,
               edgecolor="white", lw=0.8, label="Loses accuracy")
    ax.scatter(grid.loc[ok & ~pick, "sim_fraction"], grid.loc[ok & ~pick, "pearson"], s=26,
               color=COLORS["bleu"], edgecolor="white", lw=0.8, label="Within 0.005 of exact")
    ax.scatter(grid.loc[pick, "sim_fraction"], grid.loc[pick, "pearson"], s=70, color=COLORS["lsh_ebleu"],
               edgecolor=INK, lw=0.8, label="Chosen: k = 10, L = 32", zorder=3)
    ax.axhline(exact["pearson"], color=INK_2, lw=0.8)
    ax.axhline(exact["pearson"] - tol, color=INK_2, lw=0.8, ls="--")
    ax.text(0.018, exact["pearson"] + 0.001, "exact soft matching", color=INK_2, fontsize=8, va="bottom")
    ax.text(0.018, exact["pearson"] - tol - 0.001, "accuracy threshold", color=INK_2, fontsize=8, va="top")
    for _, r in grid[grid["L"] == 32].iterrows():
        ax.annotate(f"k={int(r.k)}", (r.sim_fraction, r.pearson), xytext=(0, -12),
                    textcoords="offset points", ha="center", fontsize=7, color=INK_2)
    ax.set_xscale("log")
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    ax.set_xticklabels(["2%", "5%", "10%", "20%", "50%", "100%"])
    ax.set_xlabel("Similarity computations, share of exact all-pairs matching (log scale)")
    ax.set_ylabel("Average Pearson ρ (WMT19)")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig("plots/fig2_k_L_tradeoff.png")
    plt.close(fig)


def collision_curve():
    params = json.load(open("results/selected_params.json"))
    k, L = params["k"], params["L"]
    data = pd.read_csv("data/processed/wmt19_dev.csv").sample(400, random_state=3)
    planes = hyperplanes(params["seed"])
    embedders = {}
    cos_values, collided = [], []
    mask = (1 << k) - 1
    for mt, ref, lp in zip(data["mt"], data["ref"], data["lp"]):
        lang = target_language(lp)
        embedders.setdefault(lang, None)
        if embedders[lang] is None:
            embedders[lang] = Embedder(lang)
        order = prepare(mt, ref, embedders[lang], planes).orders[0]
        same = (order.cand_keys[:, None, :L] & mask) == (order.ref_keys[None, :, :L] & mask)
        keep = order.sims < 0.9999  # identical words always collide; show real similarity only
        cos_values.append(order.sims[keep])
        collided.append(same.any(axis=2)[keep])
    cos_values = np.concatenate(cos_values)
    collided = np.concatenate(collided)

    edges = np.arange(-0.2, 1.0001, 0.1)
    centers, rates, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (cos_values >= lo) & (cos_values < hi)
        if sel.sum() >= 20:
            centers.append(cos_values[sel].mean())
            rates.append(collided[sel].mean())
            counts.append(int(sel.sum()))

    x = np.linspace(-0.2, 1.0, 200)
    theory = 1 - (1 - (1 - np.arccos(np.clip(x, -1, 1)) / np.pi) ** k) ** L

    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(x, theory, color=COLORS["bleu"], lw=1.6, label=f"Theory, eq. (10), k = {k}, L = {L}")
    ax.scatter(centers, rates, s=30, color=COLORS["chrf"], edgecolor="white", lw=0.8, zorder=3,
               label="Measured on WMT19 word pairs")
    ax.axvline(params["delta"], color=INK_2, lw=0.8, ls="--")
    ax.annotate("δ = 0.6", (params["delta"], 0.05), xytext=(4, 0), textcoords="offset points",
                color=INK_2, fontsize=8)
    ax.set_xlabel("Cosine similarity of the two words")
    ax.set_ylabel("Share compared by LSH")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig("plots/fig3_collision_curve.png")
    plt.close(fig)

    pd.DataFrame({"mean_cosine": centers, "measured_rate": rates, "pairs": counts,
                  "theory_rate": 1 - (1 - (1 - np.arccos(np.clip(centers, -1, 1)) / np.pi) ** k) ** L}
                 ).to_csv("results/collision_check.csv", index=False)


def per_pair_bars():
    t = pd.read_csv("results/test_correlations.csv")
    pairs = [p for p in t["lp"].unique() if p != "avg"] + ["avg"]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    width = 0.2
    x = np.arange(len(pairs))
    for i, m in enumerate(METRICS):
        vals = [t[(t["lp"] == p) & (t["metric"] == m)]["pearson"].iloc[0] for p in pairs]
        ax.bar(x + (i - 1.5) * width, vals, width * 0.9, color=COLORS[m], label=LABELS[m],
               edgecolor="white", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([p if p != "avg" else "average" for p in pairs])
    ax.axvline(len(pairs) - 1.5, color=AXIS, lw=0.8)
    ax.set_ylabel("Pearson ρ with human scores")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=8)
    fig.savefig("plots/fig4_test_per_pair.png")
    plt.close(fig)


def bootstrap_intervals():
    b = pd.read_csv("results/test_bootstrap.csv").set_index("comparison")
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    for i, m in enumerate(METRICS[::-1]):
        r = b.loc[m]
        ax.plot([r.ci_low, r.ci_high], [i, i], color=COLORS[m], lw=2.2, solid_capstyle="round")
        ax.scatter([r["mean"]], [i], s=40, color=COLORS[m], edgecolor="white", lw=0.8, zorder=3)
        ax.annotate(f"{r['mean']:.3f}  [{r.ci_low:.3f}, {r.ci_high:.3f}]", (r.ci_high, i),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(range(len(METRICS)))
    ax.set_yticklabels([LABELS[m] for m in METRICS[::-1]])
    ax.set_xlabel("Average Pearson ρ on WMT20, with 95% bootstrap interval")
    ax.set_xlim(left=min(b.loc[METRICS, "ci_low"]) - 0.01, right=max(b.loc[METRICS, "ci_high"]) + 0.07)
    ax.grid(axis="y", visible=False)
    fig.savefig("plots/fig5_bootstrap.png")
    plt.close(fig)


def scaling():
    s = pd.read_csv("results/scaling.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(s["reference_words"], s["exact_dot_products"], color=COLORS["bleu"], lw=1.6, marker="o", ms=4,
            label="Exact all-pairs matching")
    ax.plot(s["reference_words"], s["lsh_dot_products"], color=COLORS["chrf"], lw=1.6, marker="o", ms=4,
            label="LSH (hashing + bucket comparisons)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reference length in words (log scale)")
    ax.set_ylabel("Dot products per document (log scale)")
    ax.legend(loc="upper left", fontsize=8)

    ratio = s["lsh_cost_ratio"].to_numpy()
    words = s["reference_words"].to_numpy()
    cross = np.where((ratio[:-1] >= 1) & (ratio[1:] < 1))[0]
    if len(cross):
        i = cross[0]
        # interpolate the crossover on log-log axes
        t = np.log(ratio[i]) / (np.log(ratio[i]) - np.log(ratio[i + 1]))
        w = np.exp(np.log(words[i]) + t * (np.log(words[i + 1]) - np.log(words[i])))
        ax.axvline(w, color=INK_2, lw=0.8, ls="--")
        ax.annotate(f"LSH cheaper beyond\n≈ {w:,.0f} words", (w, ax.get_ylim()[0]), xytext=(5, 10),
                    textcoords="offset points", color=INK_2, fontsize=8)
    fig.savefig("plots/fig6_scaling.png")
    plt.close(fig)


if __name__ == "__main__":
    delta_sweep()
    kl_tradeoff()
    collision_curve()
    per_pair_bars()
    bootstrap_intervals()
    scaling()
    print("Saved figures to plots/")
