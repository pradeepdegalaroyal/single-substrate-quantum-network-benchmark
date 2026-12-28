"""Draft figure for R14: key fraction vs storage delay, R14 runs (ibm_fez), with first-campaign
zero-crossing bars for comparison. Writes draft PNG and PDF into output/third_campaign.
Style follows make_figures_R2.py (colours, font sizes, 7.0 in width). The paper figs are untouched.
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

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.8, "pdf.fonttype": 42, "ps.fonttype": 42})
K, BLUE, ORANGE, GREY = "#333333", "#257de0", "#f47230", "#9a9a9a"
W2 = 7.0

R = json.load(open(os.path.join(NEW, "results_R14.json")))
C = json.load(open(C5))
DEL = R["N3_bare_ninf"]["delays_us"]
d = np.array(DEL, float)

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.75), sharey=True, gridspec_kw={"wspace": 0.08})
STY = [("ninf", "asymptotic", "-", "o"), ("n4096", "n = 4096 (measured block)", "--", "s"),
       ("n1000000", "n = 10^6 (projected)", ":", "^")]
ARMS = [("xy4", "XY4", BLUE, True), ("bare", "Bare", ORANGE, False)]
for ia, (ax, N) in enumerate(zip(axs, (3, 4))):
    ax.axhline(0, color=K, lw=0.8)
    ax.axvspan(0, 2.0, color="#eeeeee", zorder=0, lw=0)
    k = 0
    for arm, alab, c, filled in ARMS:
        for key, nlab, ls, mk in STY:
            r = R["N%d_%s_%s" % (N, arm, key)]
            y = np.array(r["rates"], float)
            ax.plot(d, y, ls=ls, marker=mk, color=c, mfc=c if filled else "white", mec=c, mew=0.8,
                    ms=3.4, lw=1.0, zorder=3)
            if key == "n4096":
                yb = 0.02 if not filled else -0.02          # R14 bar near zero: bare above, XY4 below
                lo, hi, med = r["lo95"], r["hi95"], r["boot_median"]
                if not np.isnan(r["point"]) and r["point"] > 0:
                    ax.errorbar([r["point"]], [yb], xerr=[[max(r["point"] - lo, 0)], [max(hi - r["point"], 0)]],
                                fmt=mk, color=c, mfc=c if filled else "white", mec=c, ms=3.0, elinewidth=0.9,
                                capsize=1.5, zorder=4)
                else:
                    ax.text(0.05, 0.42 if not filled else 0.36, "%s: no positive key at 0 us, no window" % alab,
                            fontsize=6.0, color=c, va="center")
                # first campaign zero crossing for the same condition and block size, grey bar
                cc = C["N%d_%s_n4096" % (N, "dd" if arm == "xy4" else "bare")]
                ax.errorbar([cc["point"]], [0.06 if not filled else -0.06], xerr=[[cc["point"] - cc["lo95"]], [cc["hi95"] - cc["point"]]],
                            fmt="|", color=GREY, ms=4, elinewidth=0.8, capsize=1.2, zorder=2)
            k += 1
    ax.set_xlim(-0.1, 2.7)
    ax.set_ylim(-0.45, 0.50)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.56])
    ax.set_xlabel(r"Storage delay ($\mu$s), nominal")
    ax.set_title("(%s)  N = %d" % ("ab"[ia], N), loc="left", fontsize=7.5, fontweight="bold", pad=3)
axs[0].set_ylabel("Key fraction per round")
h = [Line2D([], [], color=c, ls="-", marker="o", mfc=c if f else "white", mec=c, ms=3.4, label=lab)
     for _, lab, c, f in ARMS]
h += [Line2D([], [], color=K, ls=ls, marker=mk, mfc="white", mec=K, ms=3.4, label=lab) for _, lab, ls, mk in STY]
h += [Line2D([], [], color=GREY, ls="none", marker="|", ms=5, label="First campaign crossing, 95% interval")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, handletextpad=0.4, columnspacing=1.0,
           fontsize=6.4)
fig.savefig(os.path.join(paths.out("third_campaign"), "draft_fig_R14_window.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(paths.out("third_campaign"), "draft_fig_R14_window.png"), dpi=200, bbox_inches="tight")
print("wrote draft figure PDF and PNG into", NEW)
