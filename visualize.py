"""
visualize.py — read ocean_scores.csv and produce a set of figures.

Reads:  ocean_scores.csv
Writes: figs/*.png

Figures:
  1. pca_map.png          — 2D PCA scatter of BGE embeddings, colored by dominant trait
  2. trait_distributions.png — 5 histograms of ensemble OCEAN scores
  3. v4_vs_bert.png       — 5 scatter panels comparing v4 vs BERT per trait with Pearson r
  4. trait_correlations.png — heatmap of trait-trait correlations in the ensemble
  5. top_readers.png      — bar chart of top-5 users per trait (ensemble)
"""
import csv, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.facecolor": "#0b0e14",
    "axes.facecolor": "#0b0e14",
    "savefig.facecolor": "#0b0e14",
    "axes.edgecolor": "#3a4050",
    "axes.labelcolor": "#d7dae2",
    "xtick.color": "#a8adba",
    "ytick.color": "#a8adba",
    "text.color": "#e6e8ef",
    "axes.titlecolor": "#e6e8ef",
    "font.size": 10,
})

TR = ["O", "C", "E", "A", "N"]
TRAIT_NAME = {"O":"Openness","C":"Conscientiousness","E":"Extraversion","A":"Agreeableness","N":"Neuroticism"}
COLORS = {"O":"#6ee7b7","C":"#60a5fa","E":"#fbbf24","A":"#f472b6","N":"#a78bfa"}

SRC = "ocean_scores.csv"
OUT = "figs"
os.makedirs(OUT, exist_ok=True)

rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
N = len(rows)
def col(name): return np.array([float(r[name]) for r in rows])

ens = {t: col(f"ens_{t}") for t in TR}
v4  = {t: col(f"v4_{t}")  for t in TR}
be  = {t: col(f"bert_{t}") for t in TR}
px, py = col("pca_x"), col("pca_y")

# 1. PCA map colored by dominant trait
dom = []
for i in range(N):
    scores = [ens[t][i] for t in TR]
    dom.append(TR[int(np.argmax(scores))])
fig, ax = plt.subplots(figsize=(9, 7))
for t in TR:
    idx = [i for i in range(N) if dom[i] == t]
    ax.scatter(px[idx], py[idx], c=COLORS[t], s=40, alpha=0.8,
               edgecolors="#0b0e14", linewidths=0.5, label=TRAIT_NAME[t])
ax.set_title("Reader embedding map — PCA of BGE-small vectors", fontsize=13, pad=12)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.legend(loc="best", frameon=False, fontsize=9)
ax.grid(True, alpha=0.15)
fig.tight_layout(); fig.savefig(f"{OUT}/pca_map.png", dpi=150); plt.close(fig)

# 2. trait distributions
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
for i, t in enumerate(TR):
    a = axes[i]
    a.hist(ens[t], bins=20, color=COLORS[t], edgecolor="#0b0e14", alpha=0.9)
    a.axvline(ens[t].mean(), color="#e6e8ef", lw=1, ls="--")
    a.set_title(TRAIT_NAME[t], fontsize=11)
    a.set_xlim(0, 100); a.grid(True, alpha=0.12)
axes[0].set_ylabel("readers")
fig.suptitle("Ensemble OCEAN score distributions (n={})".format(N), fontsize=12, y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/trait_distributions.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 3. v4 vs BERT per trait
fig, axes = plt.subplots(1, 5, figsize=(16, 3.3))
for i, t in enumerate(TR):
    a = axes[i]
    a.scatter(v4[t], be[t], c=COLORS[t], s=18, alpha=0.7, edgecolors="none")
    r = np.corrcoef(v4[t], be[t])[0, 1]
    a.plot([0,100],[0,100], color="#3a4050", lw=0.8, ls="--")
    a.set_title(f"{t}  r={r:+.2f}", fontsize=11)
    a.set_xlim(0,100); a.set_ylim(0,100)
    a.set_xlabel("v4 NMF");
    if i == 0: a.set_ylabel("BERT (BGE)")
    a.grid(True, alpha=0.12)
fig.suptitle("Classifier agreement: NMF topic model vs BGE transformer", fontsize=12, y=1.04)
fig.tight_layout(); fig.savefig(f"{OUT}/v4_vs_bert.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 4. trait-trait correlation heatmap (ensemble)
M = np.stack([ens[t] for t in TR], axis=1)
C = np.corrcoef(M, rowvar=False)
fig, ax = plt.subplots(figsize=(5.2, 4.6))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels(TR); ax.set_yticklabels(TR)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{C[i,j]:+.2f}", ha="center", va="center",
                color="#0b0e14" if abs(C[i,j])>0.5 else "#e6e8ef", fontsize=9)
ax.set_title("Ensemble trait cross-correlations", fontsize=12, pad=10)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout(); fig.savefig(f"{OUT}/trait_correlations.png", dpi=150); plt.close(fig)

# 5. top readers per trait
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
for i, t in enumerate(TR):
    order = np.argsort(-ens[t])[:5]
    vals = ens[t][order]
    labels = [rows[j]["uid"][:8] for j in order]
    a = axes[i]
    a.barh(range(5), vals, color=COLORS[t], edgecolor="#0b0e14")
    a.set_yticks(range(5)); a.set_yticklabels(labels, fontsize=8)
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.set_title(f"Top {TRAIT_NAME[t]}", fontsize=11)
    a.grid(True, axis="x", alpha=0.12)
fig.suptitle("Top-5 readers per trait (ensemble score)", fontsize=12, y=1.04)
fig.tight_layout(); fig.savefig(f"{OUT}/top_readers.png", dpi=150, bbox_inches="tight"); plt.close(fig)

print(f"wrote 5 figures to {OUT}/")
