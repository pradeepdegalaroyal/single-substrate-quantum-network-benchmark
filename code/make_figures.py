"""Data figures of the article: Figures 2, 4, 5 and 6 (Figures 1 and 3 are LaTeX, see figures/).

    python code/make_figures.py       (from anywhere; reproduce_all.py calls it)

Writes into figures/:
  fig2.pdf  teleportation per state; GHZ fidelity vs N
  fig4.pdf  deferred vs feed-forward; chained teleportation; gate versus idle test
  fig5.pdf  q127 Ramsey / Hahn echo; Bell |rho_00,11| and its phase, bare vs XY4
  fig6.pdf  key fraction vs storage delay (N = 3, 4), first campaign and third-campaign dense delays
Low-resolution previews go to output/previews/ and every plotted number to output/figure_numbers_R2.json.

All job files are read from data/second_campaign and the first-campaign files from data/first_campaign
(paths in code/paths.py). All analysis comes from hw/analyze_*.py and reanalysis/*.py.
Nothing here talks to IBM.
"""
import contextlib, glob, io, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths                           # noqa: E402  (archive-relative locations)
sys.path.insert(0, os.path.join(HERE, "hw"))
import _alib as A                      # noqa: E402  (sets sys.path for reanalysis modules)
import numpy as np                     # noqa: E402
import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
from matplotlib.lines import Line2D    # noqa: E402
from matplotlib.patches import Patch   # noqa: E402

import analyze_LINK as AL              # noqa: E402
import analyze_GHZ as AG               # noqa: E402
import analyze_MEM as AM               # noqa: E402
import analyze_X3B as AX               # noqa: E402
import C3_bell_quadratures as C3       # noqa: E402

FIRST = paths.FIRST
FIGS = paths.FIGS
NUMS = os.path.join(paths.OUT, "figure_numbers_R2.json")
os.makedirs(FIGS, exist_ok=True)

# ------------------------------------------------------------------ style
# print journal: 7.0 in double column, 7-8 pt text, vector PDF, Type 42 fonts.
# Colors: validated categorical slots 1-3 (blue, orange, aqua) plus near-black for the
# first-campaign reference. Every series also has its own marker and line style (grayscale-safe).
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
    "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "lines.markersize": 4.0,
    "errorbar.capsize": 1.8,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.4, "grid.linestyle": "-",
    "axes.axisbelow": True,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "mathtext.default": "regular",
})
K = "#333333"        # first-campaign reference / neutral ink
BLUE = "#257de0"     # deferred, XY4, delay arm, job 1
ORANGE = "#f47230"   # feed-forward, bare, gate arm, job 2
AQUA = "#00b894"     # readout-corrected, XY4 arm (X6), job 3
GREY = "#8c8c8c"
JOBC = [BLUE, ORANGE, AQUA, "#6a4ce2", "#008a17"]
JOBM = ["o", "s", "^", "D", "v"]
JOBLS = ["-", "--", ":", "-.", (0, (5, 1, 1, 1))]
W2 = 7.0             # double-column width (in)

NUM = {"_note": "every number plotted by make_figures.py; sd = between-job (new) or between-rep "
                "(first-campaign) sample sd, ddof=1"}


def ms(v):
    m, s = A.mean_sd(v)
    return {"mean": m, "sd": s, "values": [float(x) for x in v]}


def plabel(ax, s):
    ax.set_title(s, loc="left", fontsize=7.5, fontweight="bold", pad=3)


PREV = paths.out("previews")
os.makedirs(PREV, exist_ok=True)


def save(fig, stem, preview):
    fig.savefig(os.path.join(FIGS, stem + ".pdf"))
    fig.savefig(os.path.join(PREV, "%s_preview.png" % preview), dpi=110)
    plt.close(fig)
    print("wrote", stem + ".pdf")


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


# ------------------------------------------------------------------ data
LINK = AL.analyse(A.load("LINK"))
GHZ = AG.analyse(A.load("GHZ"))
MEM = AM.analyse(A.load("MEM"), nboot=400)
X3B_FILES = sorted(glob.glob(os.path.join(A.DATA, "X3B_job*.json")))
X3B = quiet(AX.main, X3B_FILES) if X3B_FILES else []
C_SEPT = json.load(open(os.path.join(FIRST, "batchC_summary.json")))
GHZ_SEPT = json.load(open(os.path.join(paths.OUT_REANA, "C3_ghz_phase_out.json")))
WIN = json.load(open(os.path.join(paths.OUT_REANA, "C5_windows_final_out.json")))
WIN_DELAYS = json.load(open(os.path.join(FIRST, "batchB_t5_dense.json")))["delays_us"]
NUM["sources"] = {"LINK": [j["file"] for j in LINK["jobs"]], "GHZ": [j["file"] for j in GHZ["jobs"]],
                  "MEM": [j["file"] for j in MEM["jobs"]], "X3B": [os.path.relpath(f, paths.ARCHIVE).replace(os.sep, "/") for f in X3B_FILES]}
CAPTION_NOTES = []

# ================================================================== Fig 2: rev_fidelity
STATES = AL.STATES
SLAB = [r"$|0\rangle$", r"$|1\rangle$", r"$|{+}\rangle$", r"$|{-}\rangle$",
        r"$|{+}i\rangle$", r"$|{-}i\rangle$"]
fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.45), gridspec_kw={"wspace": 0.28})

nf = {"a": {}, "b": {}}
x = np.arange(len(STATES))
ser = [
    ("First campaign, deferred", K, "s", -0.22,
     [C_SEPT["teleport"]["per_state"][s]["vals"] for s in STATES]),
    ("Second campaign, deferred", BLUE, "o", 0.0,
     [[j["tel"][s][0] for j in LINK["jobs"]] for s in STATES]),
    ("Second campaign, feed-forward", ORANGE, "^", 0.22,
     [[j["tel"][s][1] for j in LINK["jobs"]] for s in STATES]),
]
for lab, c, m, dx, vals in ser:
    st = [ms(v) for v in vals]
    a.errorbar(x + dx, [s["mean"] for s in st], yerr=[s["sd"] for s in st], fmt=m, color=c,
               mfc=c, mec="white", mew=0.5, ms=4.5, elinewidth=0.8, label=lab, zorder=3)
    six = ms([float(np.mean([v[i] for v in vals])) for i in range(len(vals[0]))])
    nf["a"][lab] = {"per_state": dict(zip(STATES, st)), "six_state_mean": six}
a.set_xticks(x)
a.set_xticklabels(SLAB)
a.set_xlim(-0.5, 5.5)
a.set_ylim(0.90, 1.0)
a.set_ylabel("Teleportation fidelity")
a.set_xlabel("Input state")
a.legend(loc="upper right", ncol=1, handletextpad=0.3)
a.text(0.02, 0.03, "Classical bound 2/3 lies below the axis range", transform=a.transAxes,
       fontsize=6.5, color=K)
plabel(a, "(a)  Teleportation by input state")
CAPTION_NOTES.append("Fig 2(a): y-axis spans 0.90-1.00, so the 2/3 classical bound is not drawn; "
                     "the panel says so in text.")

# (b) GHZ
ns_s = sorted(int(n) for n in GHZ_SEPT["per_N"])
fs = [GHZ_SEPT["per_N"][str(n)]["agg"]["F_max"] for n in ns_s]
fsv = [[r["F_max"] for r in GHZ_SEPT["per_N"][str(n)]["reps"]] for n in ns_s]
b.errorbar(ns_s, [f["mean"] for f in fs], yerr=[f["sd"] for f in fs], fmt="s-", color=K, mfc=K,
           mec="white", mew=0.5, ms=4.5, lw=1.0, label=r"First campaign, $F_{max}$", zorder=3)
ns_n = [2, 4, 6, 8]
fn = [GHZ["x7_N%d_F_max" % n] for n in ns_n]
fc = [GHZ["x7_N%d_F_max_corr" % n] for n in ns_n]
b.errorbar(np.array(ns_n) + 0.08, [v[0] for v in fn], yerr=[v[1] for v in fn], fmt="o--", color=BLUE,
           mfc=BLUE, mec="white", mew=0.5, ms=4.5, lw=1.0,
           label=r"Second campaign, $F_{max}$", zorder=3)
b.errorbar(np.array(ns_n) + 0.16, [v[0] for v in fc], yerr=[v[1] for v in fc], fmt="D:", color=AQUA,
           mfc="white", mec=AQUA, mew=1.0, ms=4.0, lw=1.1,
           label=r"Second campaign, readout-corrected $F_{max}$", zorder=3)
b.axhline(0.5, color=K, lw=0.8, ls=(0, (4, 2)))
b.text(8.25, 0.49, "GHZ entanglement witness, F = 1/2", ha="right", va="top", fontsize=6.5, color=K)
b.annotate("First campaign, N = 2, 3:\nqubits 127, 137, 147", xy=(2.05, 0.955), xytext=(2.35, 0.71), fontsize=6.3,
           color=K, ha="left", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
b.text(8.25, 0.995, "Second campaign chain: 21-22-23-16-3-4-5-6", ha="right", va="top", fontsize=6.3, color=K)
b.set_xlim(1.6, 8.4)
b.set_ylim(0.45, 1.0)
b.set_xticks(range(2, 9))
b.set_xlabel("Number of qubits N")
b.set_ylabel("GHZ fidelity")
b.legend(loc="lower left", bbox_to_anchor=(0.0, 0.13), handletextpad=0.3)
plabel(b, "(b)  GHZ states versus qubit number")
nf["b"] = {"first_F_max": {str(n): {"mean": f["mean"], "sd": f["sd"], "values": v,
                                        "layout": C_SEPT["ghz_resources"][str(n)]["layout"]}
                               for n, f, v in zip(ns_s, fs, fsv)},
           "second_F_max": {str(n): ms([j["x7"][n]["F_max"] for j in GHZ["jobs"]]) for n in ns_n},
           "second_F_max_readout_corrected": {str(n): ms([j["x7"][n]["F_max_corr"] for j in GHZ["jobs"]])
                                                for n in ns_n},
           "second_layout": [21, 22, 23, 16, 3, 4, 5, 6], "witness": 0.5}
NUM["fig2_rev_fidelity"] = nf
save(fig, "fig2", "fidelity")

# ================================================================== Fig 5: coherence (fig5.pdf)
fig = plt.figure(figsize=(W2, 4.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.5, wspace=0.25)
gtop = gs[0, :].subgridspec(1, 2, width_ratios=[1.45, 1], wspace=0.22)
ar, ae = fig.add_subplot(gtop[0]), fig.add_subplot(gtop[1])
ab, ac = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
nf = {"a_ramsey": [], "a_echo": [], "b": {}, "c": {}}

for i, j in enumerate(MEM["jobs"]):
    c, m, ls = JOBC[i], JOBM[i], JOBLS[i]
    r = j["ramsey"]
    t = np.array(j["ramsey_t_us"]); X = np.array(j["ramsey_X"])
    tt = np.linspace(0, t.max(), 1500)
    env = r["A_env"] * np.exp(-(tt / r["T2s_us"]) ** r["n"])
    Xfit = env * np.cos(2 * np.pi * r["f_kHz"] * tt * 1e-3 + r["phi0"])
    ar.plot(tt, Xfit, color=c, ls=ls, lw=0.8)
    ar.plot(t, X, m, color=c, mfc=c, mec="white", mew=0.4, ms=3.8,
            label="Repeat %d: $\\delta$ = %+.1f kHz, $T_2^*$ = %.0f $\\mu$s" % (i + 1, r["detuning_kHz"], r["T2s_us"]))
    nf["a_ramsey"].append({"job": i + 1, "file": j["file"], "t_us": j["ramsey_t_us"], "X": j["ramsey_X"],
                           "Y": j["ramsey_Y"], "f_kHz": r["f_kHz"], "detuning_kHz": r["detuning_kHz"],
                           "T2s_us": r["T2s_us"], "T2s_err": r["T2s_err"], "n": r["n"], "A_env": r["A_env"],
                           "phi0": r["phi0"]})
    # echo: free-floor fit of hw/analyze_MEM.echo_fit; amplitude refitted with tau, floor from it
    te = np.array(j["echo_t_us"]); ye = np.array(j["echo_P0"]); e = j["echo"]
    ex = AM.ex
    amp = float(np.sum((ye - e["floor"]) * np.exp(-te / e["tau_us"])) / np.sum(np.exp(-2 * te / e["tau_us"])))
    tt = np.linspace(0, te.max(), 400)
    ae.plot(tt, ex(tt, amp, e["tau_us"], e["floor"]), color=c, ls=ls, lw=0.8)
    ae.plot(te, ye, m, color=c, mfc=c, mec="white", mew=0.4, ms=3.8,
            label="Repeat %d: $T_{2,echo}$ = %.0f $\\pm$ %.0f $\\mu$s" % (i + 1, e["tau_us"], e["tau_err"]))
    nf["a_echo"].append({"job": i + 1, "t_us": j["echo_t_us"], "P0": j["echo_P0"], "tau_us": e["tau_us"],
                         "tau_err": e["tau_err"], "floor": e["floor"], "amp_plotted": amp,
                         "tau_fixed_floor_us": e.get("tau_fixed_us"), "tau_fixed_err": e.get("tau_fixed_err")})
ar.axhline(0, color=GREY, lw=0.5)
ar.set_xlim(-3, 245)
ar.set_ylim(-1.05, 1.35)
ar.set_yticks([-1, -0.5, 0, 0.5, 1])
ar.set_xlabel(r"Ramsey delay ($\mu$s)")
ar.set_ylabel(r"$\langle X\rangle$, qubit 127")
ar.legend(loc="upper right", ncol=1, fontsize=6.3, handletextpad=0.3, borderaxespad=0.15)
plabel(ar, "(a)  Ramsey decay, qubit 127")
ae.set_xlim(-8, 410)
ae.set_ylim(0.45, 1.02)
ae.set_xlabel(r"Echo delay ($\mu$s)")
ae.set_ylabel(r"$P(0)$, qubit 127")
ae.legend(loc="upper right", fontsize=6.3, handletextpad=0.3)
ae.set_title("Hahn echo", loc="left", fontsize=7.5, pad=3)

# (b), (c): Bell pair (127,137)
x4 = MEM["x4"]
pool = {"bare": [[], [], []], "xy4": [[], [], []]}
armsty = {"bare": (ORANGE, "Bare idle", "--"), "xy4": (BLUE, "XY4", "-")}
jobs4 = sorted(x4["jobs"])
for jn in jobs4:
    jr = x4["jobs"][jn]
    for arm in ("bare", "xy4"):
        c, lab, ls = armsty[arm]
        rows = jr[arm]["rows"]
        t = np.array([rr["delay_us"] for rr in rows]); y = np.array([rr["abs_rho"] for rr in rows])
        se = np.array([rr["abs_rho_se"] for rr in rows])
        dx = (jn - (len(jobs4) - 1) / 2) * 0.8 + (0.35 if arm == "xy4" else -0.35)
        filled = arm == "xy4"
        ab.errorbar(t + dx, y, yerr=se, fmt=JOBM[jn], color=c, mfc=c if filled else "white", mec=c,
                    mew=0.8, ms=3.6, elinewidth=0.6, capsize=1.2, zorder=3)
        pool[arm][0] += t.tolist(); pool[arm][1] += y.tolist(); pool[arm][2] += np.maximum(se, 1e-3).tolist()
        _, th = C3.unwrap_slope(t, np.array([rr["theta"] for rr in rows]))
        ac.plot(t + dx, th, marker=JOBM[jn], color=c, mfc=c if filled else "white", mec=c, mew=0.8,
                ms=3.6, ls=JOBLS[jn], lw=0.6)
        nf["b"].setdefault(arm, []).append({"job": jn + 1, "delay_us": t.tolist(), "abs_rho": y.tolist(),
                                            "abs_rho_se": se.tolist(), "F_pc": [rr["F_pc"] for rr in rows],
                                            "tau_exp_us": jr[arm]["fits"]["exp"].get("tau_us")})
        nf["c"].setdefault(arm, []).append({"job": jn + 1, "delay_us": t.tolist(),
                                            "theta_rad_unwrapped": th.tolist(),
                                            "theta_rad_raw": [rr["theta"] for rr in rows],
                                            "phase_slope_kHz": jr[arm]["phase_slope_kHz"]})
tt = np.linspace(0, 62, 300)
for arm in ("bare", "xy4"):
    c, lab, ls = armsty[arm]
    p, pe = C3.fit_decay(np.array(pool[arm][0]), np.array(pool[arm][1]), np.array(pool[arm][2]), "exp")
    ab.plot(tt, C3.model_eval(tt, p, "exp"), color=c, ls=ls, lw=1.1, zorder=2)
    nf["b"][arm + "_pooled_exp_fit"] = {"A": float(p[0]), "tau_us": float(p[1]), "A_err": float(pe[0]),
                                        "tau_err_us": float(pe[1]), "n_points": len(pool[arm][0])}
nf["b"]["ratio_summary"] = x4["summary"]
ab.set_xlim(-3, 64)
ab.set_ylim(0.0, 0.52)
ab.set_xlabel(r"Storage delay ($\mu$s)")
ab.set_ylabel(r"$|\rho_{00,11}|$, pair (127, 137)")
pb = nf["b"]
h_arm = [Line2D([], [], color=BLUE, ls="-", marker="o", mfc=BLUE, mec=BLUE, ms=3.6,
                label=r"XY4, pooled fit $\tau$ = %.0f $\mu$s" % pb["xy4_pooled_exp_fit"]["tau_us"]),
         Line2D([], [], color=ORANGE, ls="--", marker="o", mfc="white", mec=ORANGE, ms=3.6,
                label=r"Bare, pooled fit $\tau$ = %.0f $\mu$s" % pb["bare_pooled_exp_fit"]["tau_us"])]
h_job = [Line2D([], [], color=K, ls="none", marker=JOBM[jn], mfc="white", mec=K, ms=3.6,
                label="Repeat %d" % (jn + 1)) for jn in jobs4]
l1 = ab.legend(handles=h_arm, loc="upper right", handletextpad=0.3)
ab.add_artist(l1)
ab.legend(handles=h_job, loc="lower left", ncol=len(h_job), handletextpad=0.1, columnspacing=0.8)
plabel(ab, "(b)  Bell-pair coherence, phase corrected")

ac.axhline(0, color=GREY, lw=0.5)
ac.set_xlim(-3, 64)
ac.set_xlabel(r"Storage delay ($\mu$s)")
ac.set_ylabel(r"Coherence phase $\theta$ (rad, unwrapped)")
h_arm2 = [Line2D([], [], color=ORANGE, marker="o", mfc="white", mec=ORANGE, ms=3.6, ls="-", lw=0.6,
                 label="Bare idle"),
          Line2D([], [], color=BLUE, marker="o", mfc=BLUE, mec=BLUE, ms=3.6, ls="-", lw=0.6, label="XY4")]
h_job2 = [Line2D([], [], color=K, marker=JOBM[jn], mfc="white", mec=K, ms=3.6, ls=JOBLS[jn], lw=0.6,
                 label="Repeat %d (bare slope %.1f kHz)" % (jn + 1, x4["jobs"][jn]["bare"]["phase_slope_kHz"]))
          for jn in jobs4]
ac.legend(handles=h_arm2 + h_job2, loc="upper left", handletextpad=0.3, fontsize=6.3)
plabel(ac, "(c)  Coherence phase")
NUM["fig5_coherence"] = nf
save(fig, "fig5", "coherence")

# ================================================================== Fig 6: storage window (fig6.pdf)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.75), sharey=True, gridspec_kw={"wspace": 0.08})
NSTY = [("ninf", r"asymptotic ($n\to\infty$)", "-", "o"),
        ("n1000000", r"$n = 10^6$ (projected)", ":", "^"),
        ("n4096", r"$n = 4096$ (measured)", "--", "s")]
ARMS = [("dd", "XY4", BLUE, True), ("bare", "Bare", ORANGE, False)]
nf = {"delays_us": WIN_DELAYS}
d = np.array(WIN_DELAYS, float)
for ia, (ax, N) in enumerate(zip(axs, (3, 4))):
    ax.axhline(0, color=K, lw=0.8)
    yoff = 0.0
    k = 0
    for arm, alab, c, filled in ARMS:
        for key, nlab, ls, mk in NSTY:
            r = WIN["N%d_%s_%s" % (N, arm, key)]
            ax.plot(d, r["rates"], ls=ls, marker=mk, color=c, mfc=c if filled else "white", mec=c, mew=0.8,
                    ms=3.6, lw=1.0, zorder=3)
            yb = 0.035 * (k - 2.5)        # stagger the crossing bars around y = 0
            ax.errorbar([r["med"]], [yb], xerr=[[r["med"] - r["lo95"]], [r["hi95"] - r["med"]]], fmt=mk,
                        color=c, mfc=c if filled else "white", mec=c, mew=0.7, ms=3.0, elinewidth=0.9,
                        capsize=1.5, zorder=4)
            nf["N%d_%s_%s" % (N, "xy4" if arm == "dd" else "bare", key)] = {
                "key_fraction": r["rates"], "crossing_point_us": r["point"], "crossing_boot_median_us": r["med"],
                "crossing_95_lo_us": r["lo95"], "crossing_95_hi_us": r["hi95"], "bar_y_offset": yb}
            k += 1
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-0.8, 0.55)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 14, 20])
    ax.set_xlabel(r"Storage delay ($\mu$s)")
    plabel(ax, "(%s)  Key window, N = %d" % ("ab"[ia], N))
axs[0].set_ylabel("Key fraction per round")
h = [Line2D([], [], color=c, ls="-", marker="o", mfc=c if f else "white", mec=c, ms=3.6, label=lab)
     for _, lab, c, f in ARMS]
h += [Line2D([], [], color=K, ls=ls, marker=mk, mfc="white", mec=K, ms=3.6, label=lab) for _, lab, ls, mk in NSTY]
h += [Line2D([], [], color=K, ls="-", lw=0.9, marker="|", ms=5, mew=0.9,
             label="Zero crossing, 95% bootstrap interval")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, handletextpad=0.4,
           columnspacing=1.0)
nf["note"] = ("key_fraction from reanalysis/C5_windows_final.py (C4 bound, fixed epsilon split), "
              "per delay in delays_us; crossing bars drawn at y = 0 with small vertical offsets "
              "bar_y_offset for legibility")
NUM["fig6_window"] = nf
# First-campaign-only version, kept as a preview. Figure 6 of the article adds the third-campaign
# dense delays and is drawn by code/third_campaign/r14_fig6_R3.py.
fig.savefig(os.path.join(PREV, "fig6_first_campaign_only.pdf"))
plt.close(fig)
import shutil, subprocess
subprocess.run([sys.executable, "-I", os.path.join(paths.CODE, "third_campaign", "r14_fig6_R3.py")], check=True)
shutil.copy2(os.path.join(paths.out("third_campaign"), "fig6_R3.pdf"), os.path.join(FIGS, "fig6.pdf"))
print("wrote fig6.pdf (first and third campaign)")

# ================================================================== Fig 4: deferred vs feed-forward (fig4.pdf)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw={"wspace": 0.42,
                                                                      "width_ratios": [0.95, 1.2, 1.05]})
nf = {"a": {}, "b": [], "c": {}}
# (a)
grp = [("Teleportation\nsix-state mean", "F_def", "F_ff", lambda j, arm: j["F_" + arm]),
       ("Swap\n$F_{\\Phi^+}$", "Fswap_def", "Fswap_ff", lambda j, arm: j["swap_" + arm]["F_phi_plus"])]
for gi, (glab, kd, kf, get) in enumerate(grp):
    for arm, c_, mk, dx, lab in (("def", BLUE, "o", -0.14, "Deferred measurement"),
                                 ("ff", ORANGE, "^", 0.14, "Feed-forward")):
        v = [get(j, arm) for j in LINK["jobs"]]
        st = ms(v)
        a.plot([gi + dx + 0.07] * len(v), v, ls="none", marker=mk, mfc="white", mec=c_, mew=0.6, ms=2.8,
               zorder=2)
        a.errorbar([gi + dx], [st["mean"]], yerr=[st["sd"]], fmt=mk, color=c_, mfc=c_, mec="white", mew=0.5,
                   ms=5, elinewidth=0.9, zorder=3, label=lab if gi == 0 else None)
        nf["a"]["%s_%s" % (glab.split("\n")[0].strip(), arm)] = st
a.set_xticks([0, 1])
a.set_xticklabels([g[0] for g in grp])
a.set_xlim(-0.5, 1.5)
a.set_ylim(0.74, 1.0)
a.set_ylabel("Fidelity")
a.legend(loc="upper right", handletextpad=0.2, fontsize=6.3)
a.text(-0.34, -0.30, "Small open markers: single runs\nLarge markers: mean $\\pm$ sd", transform=a.transAxes,
       ha="left", va="top", fontsize=6.3, color=K, linespacing=1.5)
plabel(a, "(a)  Deferred vs feed-forward")

# (b) composability X3
cols = []
for i, j in enumerate(LINK["jobs"]):
    cols.append(("%d" % (i + 1), j["x3_pred_ideal_ops"], j["x3_meas"], None, j["file"]))
for i, r in enumerate(X3B):
    cols.append(("%d" % (len(LINK["jobs"]) + i + 1), r["F_pred"], r["F_meas"], r["F_pc"], r["file"]))
for xi, (lab, pr, me, pc, f) in enumerate(cols):
    b.add_patch(plt.Rectangle((xi - 0.3, pr - 0.01), 0.6, 0.02, color="#d9d9d9", lw=0, zorder=1))
    b.plot([xi - 0.3, xi + 0.3], [pr, pr], color=K, lw=1.2, zorder=2)
    b.plot([xi - 0.08], [me], "o", color=BLUE, mfc=BLUE, mec="white", mew=0.5, ms=5, zorder=3)
    if pc is not None:
        b.plot([xi + 0.12], [pc], "D", color=ORANGE, mfc="white", mec=ORANGE, mew=1.0, ms=4.2, zorder=3)
    nf["b"].append({"label": lab.replace("\n", " "), "file": f, "predicted": pr, "measured": me,
                    "phase_corrected": pc, "delta": me - pr, "delta_pc": None if pc is None else pc - pr})
if len(LINK["jobs"]) and X3B:
    b.axvline(len(LINK["jobs"]) - 0.5, color=GREY, lw=0.5, ls=":")
b.set_xticks(range(len(cols)))
b.set_xticklabels([cc[0] for cc in cols])
b.set_xlim(-0.6, len(cols) - 0.4)
b.set_ylim(0.55, 0.95)
b.set_ylabel("Six-state teleportation fidelity")
b.text(1.0, 0.575, "chain test", ha="center", va="bottom", fontsize=6.8, color=K, style="italic")
b.text((len(LINK["jobs"]) - 0.5 + len(cols) - 0.4) / 2, 0.575, "chain test with\nphase estimate", ha="center",
       va="bottom", fontsize=6.8, color=K, style="italic")
b.set_xlabel("Run")
hb = [Line2D([], [], color=K, lw=1.2, label="Predicted from swap tomography"),
      Patch(color="#d9d9d9", lw=0, label=r"$\pm$0.01 tolerance band"),
      Line2D([], [], ls="none", marker="o", color=BLUE, mec="white", ms=5, label="Measured"),
      Line2D([], [], ls="none", marker="D", color=ORANGE, mfc="white", mec=ORANGE, mew=1.0, ms=4.2,
             label="Phase corrected (runs 4 to 6)")]
b.legend(handles=hb, loc="upper center", bbox_to_anchor=(0.62, -0.27), ncol=2, handletextpad=0.4,
         columnspacing=0.8, fontsize=6.3)
plabel(b, "(b)  Chained teleportation")

# (c) X6 matched test on GHZ_4
F0 = ms([j["x7"][4]["F_max"] for j in GHZ["jobs"]])
nf["c"]["t0_GHZ4_F_max"] = F0
for arm, lab, c_, mk, ls, dx, ks in (("gates", "Added gates", ORANGE, "s", "--", -0.012, (1, 2, 4, 8)),
                                     ("delay", "Idle delay", BLUE, "o", "-", 0.0, (2, 4, 8)),
                                     ("xy4", "Idle delay with XY4", AQUA, "^", ":", 0.012, (4, 8))):
    T = [0.0] + [GHZ["jobs"][0]["x6"]["%s%d" % (arm, k)]["T_k_ns"] / 1000 for k in ks]
    st = [F0] + [ms([j["x6"]["%s%d" % (arm, k)]["F_max"] for j in GHZ["jobs"]]) for k in ks]
    filled = arm != "xy4"
    c.errorbar(np.array(T) + dx, [s["mean"] for s in st], yerr=[s["sd"] for s in st], fmt=mk, ls=ls,
               color=c_, mfc=c_ if filled else "white", mec=c_ if not filled else "white", mew=0.8 if not filled else 0.5,
               ms=4.3, lw=1.0, elinewidth=0.8, label=lab, zorder=3)
    nf["c"][arm] = {"added_time_us": T, "k": [0] + list(ks), "F_max": st}
nf["c"]["eps_ctx"] = GHZ["eps_ctx"]
nf["c"]["gamma_per_us"] = {arm: ms([j["gamma_%s_per_us" % arm] for j in GHZ["jobs"]]) for arm in ("delay", "xy4")}
c.set_xlim(-0.09, 1.18)
c.set_ylim(0.76, 0.92)
c.set_xlabel(r"Added time ($\mu$s)")
c.set_ylabel(r"GHZ$_4$ fidelity $F_{max}$")
c.legend(loc="lower left", handletextpad=0.3, fontsize=6.3)
plabel(c, "(c)  Gate vs idle test, N = 4")
NUM["fig4_link"] = nf
save(fig, "fig4", "link")

NUM["caption_notes"] = CAPTION_NOTES


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("rho")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


json.dump(clean(NUM), open(NUMS, "w"), indent=1)
print("wrote", NUMS)
