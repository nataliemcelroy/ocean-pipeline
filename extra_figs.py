"""extra_figs.py — additional figures for the LaTeX report.

Reads ocean_scores.csv and writes to figs/.
"""
import csv, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 10,
})
TR = ["O","C","E","A","N"]
NAME = {"O":"Openness","C":"Conscientiousness","E":"Extraversion","A":"Agreeableness","N":"Neuroticism"}
COL = {"O":"#10b981","C":"#3b82f6","E":"#f59e0b","A":"#ec4899","N":"#8b5cf6"}

rows = list(csv.DictReader(open("ocean_scores.csv", encoding="utf-8")))
N = len(rows)
def c(n): return np.array([float(r[n]) for r in rows])
ens = {t: c(f"ens_{t}") for t in TR}
v4  = {t: c(f"v4_{t}")  for t in TR}
be  = {t: c(f"bert_{t}") for t in TR}
std = {t: c(f"v4_std_{t}") for t in TR}
px, py = c("pca_x"), c("pca_y")
os.makedirs("figs", exist_ok=True)

# A. Pipeline diagram (schematic)
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
boxes = [
    (0.2, 1.5, "73 GB\ninteractions", "#e5e7eb"),
    (2.0, 2.6, "shelf\nvocabulary", "#dbeafe"),
    (2.0, 0.4, "sample\nreviews", "#dbeafe"),
    (4.0, 2.6, "TF-IDF\n+ NMF (v4)", "#bfdbfe"),
    (4.0, 0.4, "BGE-small\nencoder (v5)", "#fbcfe8"),
    (6.1, 2.6, "anchor\nprojection", "#93c5fd"),
    (6.1, 0.4, "cosine vs\nprose anchors", "#f9a8d4"),
    (8.1, 1.5, "ensemble\n60/40", "#fde68a"),
    (9.6, 1.5, "CSV", "#fca5a5"),
]
for x, y, t, fc in boxes:
    ax.add_patch(plt.Rectangle((x, y), 1.5, 1.0, facecolor=fc, edgecolor="#374151"))
    ax.text(x+0.75, y+0.5, t, ha="center", va="center", fontsize=9)
arrows = [((1.7,2.0),(2.0,3.1)),((1.7,2.0),(2.0,0.9)),
          ((3.5,3.1),(4.0,3.1)),((3.5,0.9),(4.0,0.9)),
          ((5.5,3.1),(6.1,3.1)),((5.5,0.9),(6.1,0.9)),
          ((7.6,3.1),(8.1,2.2)),((7.6,0.9),(8.1,1.8)),
          ((9.6,2.0),(9.6,2.0))]
for (x1,y1),(x2,y2) in arrows[:-1]:
    ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle="->", color="#374151", lw=1.2))
ax.annotate("", xy=(9.6,2.0), xytext=(9.3,2.0),
            arrowprops=dict(arrowstyle="->", color="#374151", lw=1.2))
fig.suptitle("Figure A — Pipeline overview", fontsize=11)
fig.tight_layout(); fig.savefig("figs/pipeline_diagram.png", dpi=160); plt.close(fig)

# B. Ensemble vs v4, vs BERT (two panels)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax_, source, label in [(axes[0], v4, "v4 NMF"), (axes[1], be, "v5 BERT")]:
    for t in TR:
        ax_.scatter(source[t], ens[t], c=COL[t], s=14, alpha=0.55, label=NAME[t])
    ax_.plot([0,100],[0,100], color="#9ca3af", lw=0.8, ls="--")
    ax_.set_xlabel(label); ax_.set_ylabel("ensemble"); ax_.set_xlim(0,100); ax_.set_ylim(0,100)
    ax_.grid(True, alpha=0.2)
axes[0].legend(loc="upper left", fontsize=7, frameon=False)
fig.suptitle("Component vs ensemble scores", fontsize=11)
fig.tight_layout(); fig.savefig("figs/ensemble_components.png", dpi=160); plt.close(fig)

# C. Bootstrap uncertainty by rated-book count
n_books = c("n_books")
fig, ax = plt.subplots(figsize=(7, 4))
mean_std = np.mean(np.stack([std[t] for t in TR]), axis=0)
ax.scatter(n_books, mean_std, c="#3b82f6", s=18, alpha=0.7, edgecolors="none")
order = np.argsort(n_books)
# smoothed mean
from numpy import convolve, ones
window = 30
smooth = np.convolve(mean_std[order], ones(window)/window, mode="valid")
ax.plot(n_books[order][window-1:], smooth, color="#ef4444", lw=2, label="rolling mean (30)")
ax.set_xlabel("books rated"); ax.set_ylabel("mean bootstrap std across traits")
ax.set_title("Bootstrap uncertainty shrinks with reading history")
ax.legend(frameon=False); ax.grid(True, alpha=0.2)
fig.tight_layout(); fig.savefig("figs/bootstrap_vs_n.png", dpi=160); plt.close(fig)

# D. Radar chart for three archetype users (highest O, C, N)
def radar(ax, vals, color, label):
    angles = np.linspace(0, 2*np.pi, len(TR), endpoint=False).tolist()
    vals = list(vals) + [vals[0]]
    angles = angles + [angles[0]]
    ax.plot(angles, vals, color=color, lw=2, label=label)
    ax.fill(angles, vals, color=color, alpha=0.18)

fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
for tr, col in [("O", COL["O"]), ("C", COL["C"]), ("N", COL["N"])]:
    idx = int(np.argmax(ens[tr]))
    vals = [ens[t][idx] for t in TR]
    uid = rows[idx]["uid"][:8]
    radar(ax, vals, col, f"max {tr}: {uid}")
ax.set_xticks(np.linspace(0, 2*np.pi, len(TR), endpoint=False))
ax.set_xticklabels(TR, fontsize=11)
ax.set_yticks([20,40,60,80]); ax.set_ylim(0, 100)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8, frameon=False)
ax.set_title("Figure D — Archetype reader radars", fontsize=11, pad=20)
fig.tight_layout(); fig.savefig("figs/radar_archetypes.png", dpi=160); plt.close(fig)

# E. PCA hex density
fig, ax = plt.subplots(figsize=(7, 5))
hb = ax.hexbin(px, py, gridsize=22, cmap="viridis", mincnt=1)
fig.colorbar(hb, ax=ax, label="readers")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("Reader density in BGE embedding PCA space")
ax.grid(True, alpha=0.15)
fig.tight_layout(); fig.savefig("figs/pca_density.png", dpi=160); plt.close(fig)

print("wrote 5 extra figures")
