"""Figure 6 replacement (draft R3): first-campaign storage-window curves plus the new dense-delay points.

Style follows the R2 Figure 6 code (reanalysis C5 json -> make_figures_R2.py, 'rev_window'): two panels N = 3, 4,
blue = XY4, orange = bare, circles solid = asymptotic, squares dashed = n = 4096, triangles dotted = n = 10^6,
zero-crossing bars with bootstrap intervals at y = 0. Writes fig6_R3.pdf and fig6_R3.png into output/third_campaign
only. The paper's figs folder is not touched.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

NEW = paths.THIRD
C5 = os.path.join(paths.OUT_REANA, "C5_windows_final_out.json")
B1 = os.path.join(paths.FIRST, "batchB_t5_dense.json")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.6, "pdf.fonttype": 42, "ps.fonttype": 42})
K, BLUE, ORANGE, GREY = "#333333", "#257de0", "#f47230", "#9a9a9a"
W2 = 7.0

C = json.load(open(C5))
WIN_DELAYS = json.load(open(B1))["delays_us"]          # first campaign: 0, 2, 4, 6, 8, 10, 14, 20 us
R = json.load(open(os.path.join(NEW, "results_R14.json")))   # new: runs 1 and 2 (N = 3 and N = 4)
R3 = json.load(open(os.path.join(NEW, "results_run3.json")))  # run 3 (N = 4)
DEN = R["N3_bare_ninf"]["delays_us"]

NSTY = [("ninf", "asymptotic", "-", "o"), ("n1000000", r"$n = 10^6$ (projected)", ":", "^"),
        ("n4096", r"$n = 4096$ (measured block)", "--", "s")]
ARMS = [("dd", "xy4", "XY4", BLUE, True), ("bare", "bare", "Bare", ORANGE, False)]

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
for ia, (ax, N) in enumerate(zip(axs, (3, 4))):
    ax.axhline(0, color=K, lw=0.8)
    ax.axvspan(0, 2.0, color="#eeeeee", zorder=0, lw=0)
    for arm_c, arm_n, alab, c, filled in ARMS:
        # first campaign curves (solid/dotted/dashed as in the R2 Figure 6)
        d1 = np.array(WIN_DELAYS, float)
        for key, nlab, ls, mk in NSTY:
            r = C["N%d_%s_%s" % (N, arm_c, key)]
            ax.plot(d1, r["rates"], ls=ls, marker=mk, color=c, mfc=c if filled else "white", mec=c, mew=0.8,
                    ms=3.2, lw=0.9, alpha=0.55, zorder=2)
        # new dense-delay points, runs 1 and 2 (N = 3, N = 4)
        d2 = np.array(DEN, float)
        for key, nlab, ls, mk in NSTY:
            r = R["N%d_%s_%s" % (N, arm_n, key)]
            ax.plot(d2, r["rates"], ls=ls, marker=mk, color=c, mfc=c if filled else "white", mec=c, mew=0.8,
                    ms=3.4, lw=1.1, zorder=3)
        if N == 4:   # run 3 (N = 4 repeat): n = 4096 only, drawn as small crosses
            r3 = R3["N4_%s_n4096" % ("xy4" if filled else "bare")]
            ax.plot(d2, r3["run3_rates"], ls="none", marker="x", color=c, ms=3.4, mew=0.9, zorder=4)
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 14, 20])
    ax.set_xlabel(r"Storage delay ($\mu$s)")
    ax.set_title("(%s)  N = %d" % ("ab"[ia], N), loc="left", fontsize=7.5, fontweight="bold", pad=3)
axs[0].set_ylabel("Key fraction per round")
h = [Line2D([], [], color=c, ls="-", marker="o", mfc=c if f else "white", mec=c, ms=3.4, label=lab)
     for _, _, lab, c, f in ARMS]
h += [Line2D([], [], color=K, ls=ls, marker=mk, mfc="white", mec=K, ms=3.4, label=lab) for _, lab, ls, mk in NSTY[::-1]]
h += [Line2D([], [], color=K, ls="none", marker="x", ms=3.4, label="run 3, N = 4 repeat (n = 4096)"),
      Line2D([], [], color=GREY, lw=0.9, alpha=0.55, label="first campaign (faded), 0 to 20 $\mu$s")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, handletextpad=0.4,
           columnspacing=1.0)
fig.savefig(os.path.join(paths.out("third_campaign"), "fig6_R3.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(paths.out("third_campaign"), "fig6_R3.png"), dpi=200, bbox_inches="tight")
print("wrote fig6_R3.pdf and fig6_R3.png")
