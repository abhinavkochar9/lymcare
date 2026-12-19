"""Figure 3 (KDI by exercise and group) from the data, in the layout of the manuscript of 18 Dec 2026:
column width, no title, exercises down the side, KDI along the bottom, survivors above healthy in
each row, shading = estimated distribution, black bar = median, one point per scored recording.

Reads the trial values the scoring run wrote (nothing is rescored) and writes
out/main/KDI_violin_column.pdf and .png, and out/main/KDI_violin_column_values.txt (what is drawn).

    /opt/conda/bin/python rerun_figure3.py
"""
import importlib.util, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
LF = os.path.join(HOME, "research/projects/lymphfit/LF_Prototype")
DATA = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/rerun_2026-12-18")
spec = importlib.util.spec_from_file_location("mixed_model", os.path.join(LF, "revision/results_revision/01_kdi_cohort/mixed_model.py"))
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
ORDER = sorted(mm.EX_ORDER, key=lambda e: mm.EX_PRETTY[e])                # alphabetical, as in the manuscript's figure
GROUPS = [("survivor", "Survivors", "#b5452b", +0.19, "o"), ("healthy", "Healthy", "#2f6f8f", -0.19, "s")]

df = pd.read_csv(os.path.join(DATA, "out_private", "main", "trials.csv")).dropna(subset=["kdi"])
fig, ax = plt.subplots(figsize=(3.5, 3.0))
rng = np.random.default_rng(3)
xmax = float(df.kdi.max())
grid = np.linspace(0, xmax * 1.02, 400)
notes = []
for row, ex in enumerate(ORDER):
    y0 = len(ORDER) - 1 - row
    for coh, label, col, dy, marker in GROUPS:
        v = df[(df.cohort == coh) & (df.exercise == ex)].kdi.values
        y = y0 + dy
        if len(v) >= 2 and np.std(v) > 0:
            dens = stats.gaussian_kde(v)(grid)
            dens = 0.16 * dens / dens.max()
            keep = (grid >= max(0, v.min() - 0.6)) & (grid <= v.max() + 0.6)
            ax.fill_between(grid[keep], y - dens[keep], y + dens[keep], color=col, alpha=0.22, linewidth=0, zorder=1)
        jit = rng.uniform(-0.07, 0.07, len(v))
        if coh == "survivor":
            ax.scatter(v, y + jit, s=7, marker=marker, color=col, alpha=0.9, linewidths=0, zorder=2)
        else:
            ax.scatter(v, y + jit, s=7, marker=marker, facecolors="none", edgecolors=col, linewidths=0.6, zorder=2)
        ax.plot([np.median(v)] * 2, [y - 0.16, y + 0.16], color="black", lw=1.2, zorder=3, solid_capstyle="butt")
        notes.append(f"{mm.EX_PRETTY[ex]:18s} {label:9s} n {len(v):2d}  median {np.median(v):.2f}  highest {v.max():.2f}  above 5: {int((v > 5).sum())}")
ax.scatter([], [], s=9, marker="o", color=GROUPS[0][2], linewidths=0, label="Survivors")
ax.scatter([], [], s=9, marker="s", facecolors="none", edgecolors=GROUPS[1][2], linewidths=0.6, label="Healthy")
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([mm.EX_PRETTY[e] for e in ORDER[::-1]], fontsize=7)
ax.set_ylim(-0.55, len(ORDER) - 0.45)
ax.set_xlim(-0.5, xmax * 1.04); ax.set_xticks([0, 5, 10, 15]); ax.tick_params(axis="x", labelsize=7); ax.tick_params(axis="y", length=0)
ax.set_xlabel("KDI (mean |z|)", fontsize=8)
ax.legend(fontsize=7, frameon=False, loc="lower right", handletextpad=0.3, borderaxespad=0.2)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
fig.tight_layout(pad=0.3)
out = os.path.join(HERE, "out", "main", "KDI_violin_column")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300); plt.close(fig)
open(out + "_values.txt", "w").write("Figure 3, what is drawn (one point per scored recording; black bar = median)\n" + "\n".join(notes) + "\n")
print("\n".join(notes)); print("written:", out + ".pdf")
