# -*- coding: utf-8 -*-
"""C7 re-analysis: job structure, teleportation uncertainty with the acquisition
structure preserved, a rep (time-block) random effect as a drift term, the
cross-campaign differences, and Ramsey / echo / XY4 identifiability.

Reads only the archived first-campaign-2026 raw counts in data/first_campaign.
Writes nothing except stdout (and an optional JSON next to this script).

Usage:  python -I C7_bootstrap.py
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os, itertools
import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
RES = paths.FIRST
J = lambda f: json.load(open(os.path.join(RES, f)))
A, B, C, D = (J("batchA_coherence.json"), J("batchB_t5_dense.json"),
              J("batchC_fidelities.json"), J("batchD_swap_tomo.json"))
NBOOT = 20000
OUT = {}


def hdr(s):
    print("\n" + "=" * 76 + "\n" + s + "\n" + "=" * 76)


def pct(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# 1. Job structure
# ---------------------------------------------------------------------------
hdr("1. JOB STRUCTURE (one IBM job per batch; reps are blocks inside the job)")
rows = []
for name, d in (("A coherence", A), ("B T5 dense", B), ("C fidelities", C),
                ("D swap/BBM92", D)):
    recs = d["records"]
    reps = [r["rep"] for r in recs]
    R = d["reps"]
    per = len(recs) // R
    # rep-major check: rep index is non-decreasing along the PUB list
    rep_major = all(reps[i] <= reps[i + 1] for i in range(len(reps) - 1))
    blocks = [(min(i for i, r in enumerate(reps) if r == k),
               max(i for i, r in enumerate(reps) if r == k)) for k in range(R)]
    shots = {sum(r["counts"].values()) for r in recs}
    row = dict(batch=name, job_id=d["job_id"], circuits=len(recs), shots=sorted(shots),
               reps=R, circuits_per_rep=per, rep_major=rep_major, blocks=blocks,
               usage_s=d["usage"], wall_s=round(d["wall_s"], 1),
               total_shots=len(recs) * list(shots)[0],
               usage_per_rep_s=round(d["usage"] / R, 1))
    rows.append(row)
    print("  %-13s job %s  %3d circ x %s shots  reps %d (%d circ/rep)  rep-major %s"
          % (name, d["job_id"], len(recs), sorted(shots), R, per, rep_major))
    print("                PUB blocks per rep %s   usage %s s (~%.0f s per rep block)  wall %.1f s"
          % (blocks, d["usage"], d["usage"] / R, d["wall_s"]))
tel_idx = [i for i, r in enumerate(C["records"]) if r["kind"] == "teleport"]
print("  teleport PUB indices inside job C:", tel_idx)
OUT["jobs"] = rows
OUT["teleport_pub_index"] = tel_idx

# rep-to-rep scatter of every repeated circuit vs binomial (P(last bit = 0))
from collections import defaultdict
print("\n  rep-to-rep scatter of identical circuits vs binomial shot noise:")
for name, d in (("A", A), ("B", B), ("C", C), ("D", D)):
    g = defaultdict(list)
    for r in d["records"]:
        key = tuple((k, str(v)) for k, v in r.items()
                    if k not in ("rep", "counts", "depth", "n2q", "shots", "layout"))
        g[key].append(r["counts"])
    chi, dof = 0.0, 0
    for cl in g.values():
        n = sum(cl[0].values())
        p = np.array([sum(v for b_, v in c.items() if b_.replace(" ", "")[-1] == "0")
                      for c in cl]) / n
        pm = p.mean()
        if len(cl) < 2 or pm * (1 - pm) * n < 5:
            continue
        chi += np.sum((p - pm) ** 2) / (pm * (1 - pm) / n); dof += len(cl) - 1
    print("     batch %s  chi2 %.1f on %d df  ratio %.2f  P(larger) %.2f"
          % (name, chi, dof, chi / dof, 1 - stats.chi2.cdf(chi, dof)))

# ---------------------------------------------------------------------------
# 2. Teleportation
# ---------------------------------------------------------------------------
hdr("2. TELEPORTATION, 6 states x 3 reps x 4096 shots (all inside job C)")
STATES = ["0", "1", "+", "-", "+i", "-i"]
POLE, EQU = [0, 1], [2, 3, 4, 5]
SH = C["shots"]
R = C["reps"]


def p0(counts):
    tot = sum(counts.values())
    return sum(v for k, v in counts.items() if k.replace(" ", "")[-1] == "0"), tot


K = np.zeros((6, R), int)          # successes
for r in C["records"]:
    if r["kind"] == "teleport":
        k, n = p0(r["counts"])
        assert n == SH
        K[STATES.index(r["state"]), r["rep"]] = k
F = K / SH
S = 6
mean = F.mean()
gap = F[POLE].mean() - F[EQU].mean()
d01 = F[0].mean() - F[1].mean()
print("  F[s,r]=\n", np.round(F, 4))
print("  six-state mean %.5f   pole-equator gap %.5f   |0>-|1> %.5f" % (mean, gap, d01))
rep_means = F.mean(axis=0)
print("  per-rep means (rep 0,1,2 = PUB order = time order if PUBs run in list order):",
      np.round(rep_means, 5))
n_down = int(np.sum(F[:, 2] < F[:, 0]))
print("  states with rep2 < rep0: %d of 6" % n_down)

rng = np.random.default_rng(0)

# (a) original manuscript bootstrap, exactly as artifact/reproduce.py
vv = F.copy()
b = []
for _ in range(NBOOT):
    i = rng.integers(0, R, size=vv.shape)
    b.append(np.mean(np.take_along_axis(vv, i, axis=1)))
orig = pct(np.array(b))
rng2 = np.random.default_rng(0)
_ = [rng2.integers(0, R, size=vv.shape) for __ in range(NBOOT)]
gp = []
for _ in range(NBOOT):
    gp.append(F[POLE][:, rng2.integers(0, 3, size=2)].mean()
              - F[EQU][:, rng2.integers(0, 3, size=4)].mean())
orig_gap = pct(np.array(gp))
print("\n  (a) manuscript bootstrap (reps resampled independently per state):")
print("      mean [%.4f, %.4f]   gap [%.4f, %.4f]" % (orig + orig_gap))

rng = np.random.default_rng(12345)


def summarise(Fb):
    m = Fb.mean(axis=(1, 2))
    g = Fb[:, POLE, :].mean(axis=(1, 2)) - Fb[:, EQU, :].mean(axis=(1, 2))
    z = Fb[:, 0, :].mean(axis=1) - Fb[:, 1, :].mean(axis=1)
    return pct(m), pct(g), pct(z), float(m.std(ddof=1)), float(g.std(ddof=1))


# (b) shots only: binomial resample of every circuit, states and reps fixed
Fb = rng.binomial(SH, np.broadcast_to(F, (NBOOT, 6, R))) / SH
shot = summarise(Fb)

# (c) hierarchical stratified: states fixed; reps resampled within each state;
#     then shots resampled within the chosen circuit
idx = rng.integers(0, R, size=(NBOOT, 6, R))
P = np.take_along_axis(np.broadcast_to(F, (NBOOT, 6, R)), idx, axis=2)
Fb = rng.binomial(SH, P) / SH
hier = summarise(Fb)

# (d) block (cluster) bootstrap: the SAME rep index is drawn for all six states,
#     so the shared conditions of one rep block stay together; plus shots
ridx = rng.integers(0, R, size=(NBOOT, R))
P = F[:, ridx].transpose(1, 0, 2)            # NBOOT x 6 x R
Fb = rng.binomial(SH, P) / SH
block = summarise(Fb)
n_distinct = len({tuple(sorted(x)) for x in itertools.product(range(R), repeat=R)})

print("\n  (b) shot-only parametric bootstrap:   mean [%.4f, %.4f]  gap [%.4f, %.4f]  |0>-|1> [%.4f, %.4f]"
      % (shot[0] + shot[1] + shot[2]))
print("  (c) hierarchical (reps|state, shots): mean [%.4f, %.4f]  gap [%.4f, %.4f]  |0>-|1> [%.4f, %.4f]"
      % (hier[0] + hier[1] + hier[2]))
print("  (d) rep-block + shots:                mean [%.4f, %.4f]  gap [%.4f, %.4f]  |0>-|1> [%.4f, %.4f]"
      % (block[0] + block[1] + block[2]))
print("      (block bootstrap with R=3 has only %d distinct rep multisets)" % n_distinct)

# (e) two-way random-effect model F_sr = mu + a_s (fixed) + b_r (random, time block) + e_sr
grand = F.mean()
a_s = F.mean(axis=1) - grand
b_r = F.mean(axis=0) - grand
resid = F - grand - a_s[:, None] - b_r[None, :]
SS_rep = S * np.sum(b_r ** 2); df_rep = R - 1
SS_res = np.sum(resid ** 2);  df_res = (S - 1) * (R - 1)
MS_rep, MS_res = SS_rep / df_rep, SS_res / df_res
shot_var = float(np.mean(F * (1 - F) / SH))
sig_b2 = max((MS_rep - MS_res) / S, 0.0)
Fstat = MS_rep / MS_res
p_rep = 1 - stats.f.cdf(Fstat, df_rep, df_res)
# residual-vs-shot test: is state x rep scatter larger than binomial?
chi_res = SS_res / shot_var
p_res = 1 - stats.chi2.cdf(chi_res, df_res)
print("\n  (e) two-way model, states fixed, rep = random time-block effect")
print("      MS_rep %.3e (df %d)  MS_res %.3e (df %d)  binomial var per circuit %.3e"
      % (MS_rep, df_rep, MS_res, df_res, shot_var))
print("      residual / binomial = %.2f  (chi2 %.1f on %d df, p = %.2f)"
      % (MS_res / shot_var, chi_res, df_res, p_res))
print("      F test for rep effect: F = %.2f, p = %.3f ; sigma_rep (drift sd) = %.5f"
      % (Fstat, p_rep, math.sqrt(sig_b2)))
se_shot = math.sqrt(shot_var / (S * R))
se_re = math.sqrt(MS_rep / (S * R))                  # = sd(rep means)/sqrt(R)
t2 = stats.t.ppf(0.975, df_rep)
re_ci = (grand - t2 * se_re, grand + t2 * se_re)
z_ci = (grand - 1.96 * se_re, grand + 1.96 * se_re)
print("      shot-only SE %.5f -> +/-%.4f ; rep-block SE %.5f (= sd of rep means %.5f / sqrt 3)"
      % (se_shot, 1.96 * se_shot, se_re, rep_means.std(ddof=1)))
print("      mean with drift term, t(2): [%.4f, %.4f]   (normal approx [%.4f, %.4f])"
      % (re_ci + z_ci))
# linear drift in rep index
X = np.column_stack([np.eye(S)[np.repeat(np.arange(S), R)],
                     np.tile(np.arange(R) - 1.0, S)])
y = F.ravel()
beta, ss, *_ = np.linalg.lstsq(X, y, rcond=None)
dof = len(y) - X.shape[1]
s2 = float(np.sum((y - X @ beta) ** 2) / dof)
cov = s2 * np.linalg.inv(X.T @ X)
slope, slope_se = beta[-1], math.sqrt(cov[-1, -1])
print("      linear trend in rep index: %.5f +/- %.5f per rep block (t = %.2f, df %d, p = %.3f)"
      % (slope, slope_se, slope / slope_se, dof, 2 * (1 - stats.t.cdf(abs(slope / slope_se), dof))))
# gap and |0>-|1>: per-rep contrasts, rep effect cancels
g_r = F[POLE].mean(axis=0) - F[EQU].mean(axis=0)
z_r = F[0] - F[1]
for nm, v in (("gap", g_r), ("|0>-|1>", z_r)):
    se = v.std(ddof=1) / math.sqrt(R)
    print("      %-8s per-rep %s -> mean %.4f, t(2) 95%% [%.4f, %.4f]"
          % (nm, np.round(v, 4), v.mean(), v.mean() - t2 * se, v.mean() + t2 * se))
var_gap_rep = 0.75 * shot_var                  # binomial variance of one per-rep gap
x_gap = (R - 1) * g_r.var(ddof=1) / var_gap_rep
print("      per-rep gap scatter vs binomial: chi2 %.2e on 2 df, P(this small) = %.1e"
      " -> the t(2) gap interval is not usable" % (x_gap, stats.chi2.cdf(x_gap, R - 1)))
ws = np.sum((F - F.mean(axis=1, keepdims=True)) ** 2) / shot_var
print("      within-state scatter vs binomial: chi2 %.1f on 12 df, P(lower) = %.3f"
      % (ws, stats.chi2.cdf(ws, 12)))
gse = g_r.std(ddof=1) / math.sqrt(R)
zse = z_r.std(ddof=1) / math.sqrt(R)
# gap from the two-way model residual (uses all 10 residual df)
c = np.zeros(S); c[POLE] = 1 / 2; c[EQU] = -1 / 4
gse_model = math.sqrt(MS_res * np.sum(c ** 2) / R)
tres = stats.t.ppf(0.975, df_res)
print("      gap from model residual (df %d): %.4f +/- %.4f -> [%.4f, %.4f]"
      % (df_res, gap, tres * gse_model, gap - tres * gse_model, gap + tres * gse_model))

# (f) sensitivity: day-scale calibration term taken from campaign 1 vs 2
sig_cal = abs(0.9515 - 0.93) / math.sqrt(2)
tot = math.sqrt(se_re ** 2 + sig_cal ** 2)
print("\n  (f) sensitivity only: if a between-day term equal to |0.9515-0.93|/sqrt2 = %.4f is added,"
      % sig_cal)
print("      the mean becomes %.4f +/- %.4f (1.96 sigma) -> [%.4f, %.4f]; still far above 2/3"
      % (grand, 1.96 * tot, grand - 1.96 * tot, grand + 1.96 * tot))

OUT["teleport"] = dict(
    F=F.tolist(), mean=grand, gap=gap, d01=d01, rep_means=rep_means.tolist(),
    orig=dict(mean=orig, gap=orig_gap), shot=dict(mean=shot[0], gap=shot[1], d01=shot[2]),
    hier=dict(mean=hier[0], gap=hier[1], d01=hier[2]),
    block=dict(mean=block[0], gap=block[1], d01=block[2]),
    MS_rep=MS_rep, MS_res=MS_res, shot_var=shot_var, sigma_rep=math.sqrt(sig_b2),
    F_rep=Fstat, p_rep=p_rep, p_res=p_res, se_shot=se_shot, se_re=se_re,
    re_ci_t2=re_ci, slope=slope, slope_se=slope_se,
    gap_t2=(g_r.mean() - t2 * gse, g_r.mean() + t2 * gse),
    gap_model=(gap - tres * gse_model, gap + tres * gse_model),
    d01_t2=(z_r.mean() - t2 * zse, z_r.mean() + t2 * zse))

# ---------------------------------------------------------------------------
# 3. Cross-campaign differences
# ---------------------------------------------------------------------------
hdr("3. CROSS-CAMPAIGN DIFFERENCES (campaign 1 values from 1Q_hardware_OJCOMS.tex)")
cc = [("Teleport mean F", 0.93, 0.9515, 0.0013, "OJCOMS l.585"),
      ("Bell (GHZ2) F", 0.97, 0.9662, 0.0004, "OJCOMS l.600"),
      ("GHZ4 F", 0.94, 0.9022, 0.0062, "OJCOMS l.600"),
      ("Swap F", 0.92, 0.8702, 0.0027, "OJCOMS l.620"),
      ("BBM92 sifted Q", 0.014, 0.0193, 0.0014, "OJCOMS l.635")]
dl = []
for nm, c1, c2, sd2, src in cc:
    dl.append(c2 - c1)
    print("  %-16s c1 %.3f  c2 %.4f +/- %.4f  delta %+.4f   (%s)" % (nm, c1, c2, sd2, c2 - c1, src))
dl = np.array(dl)
fid = dl[[0, 2, 3]]; fid4 = dl[:4]; four = dl[[0, 2, 3, 4]]
for nm, v in (("3 fidelities (tel, GHZ4, swap)", fid), ("4 fidelities (+Bell)", fid4),
              ("4 quantities of RESULTS_SUMMARY (tel, GHZ4, swap, Q)", four)):
    print("  %-52s max|d| %.4f  RMS %.4f  mean %+.4f"
          % (nm, np.abs(v).max(), math.sqrt(np.mean(v ** 2)), v.mean()))
print("  campaign-1 values carry 2 significant digits (rounding +/-0.005), no uncertainty,"
      " and no recorded physical layout.")
OUT["cross"] = dict(rows=cc, delta=dl.tolist())

# ---------------------------------------------------------------------------
# 4. Ramsey, echo and Bell-XY4 identifiability (batch A)
# ---------------------------------------------------------------------------
hdr("4. RAMSEY / ECHO / XY4 IDENTIFIABILITY (batch A, q127, 7 delays x 2 reps x 2048)")
delays = np.array(A["delays_us"], float)
SA = A["shots"]


def p0_1q(c):
    tot = sum(c.values())
    return sum(v for k, v in c.items() if k.replace(" ", "")[-1] == "0") / tot


def series(kind, rep=None):
    y = []
    for t in A["delays_us"]:
        v = [p0_1q(r["counts"]) for r in A["records"]
             if r["kind"] == kind and r["delay_us"] == t and (rep is None or r["rep"] == rep)]
        y.append(np.mean(v))
    return np.array(y)


def ram(t, Amp, T2s, nn, d, ph):
    return 0.5 + Amp * np.exp(-((t / T2s) ** nn)) * np.cos(2 * np.pi * d * t + ph)


LB = [0.1, 1, 0.4, 1 / 2000., -np.pi]; UB = [0.6, 2000, 3.0, 1 / 10., np.pi]
P0 = [0.49, 99, 1.0, 1 / 117.0, 0.0]
names = ["A", "T2*", "n", "delta", "phi0"]


def fit_ramsey(y, sig, p0=P0, fix=None):
    if fix is None:
        p, cov = curve_fit(ram, delays, y, p0=p0, sigma=sig, absolute_sigma=True,
                           maxfev=200000, bounds=(LB, UB))
    else:
        k, val = fix
        f = lambda t, *q: ram(t, *(list(q[:k]) + [val] + list(q[k:])))
        lb = LB[:k] + LB[k + 1:]; ub = UB[:k] + UB[k + 1:]; pp = p0[:k] + p0[k + 1:]
        q, cq = curve_fit(f, delays, y, p0=pp, sigma=sig, absolute_sigma=True,
                          maxfev=200000, bounds=(lb, ub))
        p = np.array(list(q[:k]) + [val] + list(q[k:])); cov = None
    chi2 = float(np.sum(((y - ram(delays, *p)) / sig) ** 2))
    return p, cov, chi2


y = series("ramsey")
sig_ms = np.full_like(y, 1 / math.sqrt(2 * SA))          # what reproduce.py uses
sig_bin = np.sqrt(np.clip(y * (1 - y), 1e-4, None) / (2 * SA))   # binomial, pooled 2 reps
for lab, sg in (("manuscript sigma 1/sqrt(2*2048)=%.4f" % sig_ms[0], sig_ms),
                ("binomial sigma (pooled 4096 shots)", sig_bin)):
    p, cov, chi2 = fit_ramsey(y, sg)
    err = np.sqrt(np.diag(cov))
    corr = cov / np.outer(err, err)
    print("\n  pooled fit, %s" % lab)
    for nm, v, e in zip(names, p, err):
        sc = 1000 if nm == "delta" else 1
        print("     %-5s = %9.4f +/- %8.4f%s" % (nm, v * sc, e * sc, " kHz" if nm == "delta" else ""))
    print("     chi2 = %.2f on %d dof, chi2/dof = %.2f" % (chi2, len(y) - 5, chi2 / (len(y) - 5)))
    print("     correlation matrix (A, T2*, n, delta, phi0):")
    for i in range(5):
        print("       " + " ".join("%+.2f" % corr[i, j] for j in range(5)))
    print("     condition number of cov (scaled corr): %.1e" % np.linalg.cond(corr))
    if "binomial" in lab:
        OUT["ramsey_pooled_binom"] = dict(p=p.tolist(), err=err.tolist(), chi2=chi2, corr=corr.tolist())
    else:
        OUT["ramsey_pooled_ms"] = dict(p=p.tolist(), err=err.tolist(), chi2=chi2, corr=corr.tolist())

# per-rep fits
print("\n  per-rep Ramsey fits (binomial sigma, 2048 shots, 2 dof each):")
per_rep = []
for rp in range(A["reps"]):
    yr = series("ramsey", rp)
    sg = np.sqrt(np.clip(yr * (1 - yr), 1e-4, None) / SA)
    best = None
    for T0 in (40, 70, 100, 150, 300):
        for n0 in (0.8, 1.0, 1.5, 2.0):
            try:
                p, cov, chi2 = fit_ramsey(yr, sg, p0=[0.49, T0, n0, 1 / 117.0, 0.0])
            except Exception:
                continue
            if best is None or chi2 < best[2]:
                best = (p, cov, chi2)
    p, cov, chi2 = best
    err = np.sqrt(np.diag(cov))
    per_rep.append(dict(p=p.tolist(), err=err.tolist(), chi2=chi2))
    print("     rep %d  A %.3f  T2* %6.1f +/- %6.1f us  n %.2f +/- %.2f  delta %.2f +/- %.2f kHz"
          "  phi0 %+.2f  chi2 %.2f"
          % (rp, p[0], p[1], err[1], p[2], err[2], 1000 * p[3], 1000 * err[3], p[4], chi2))
    print("            P0(t) =", np.round(yr, 4))
OUT["ramsey_per_rep"] = per_rep

# profile in T2* : refit the other 4 parameters at fixed T2*
print("\n  profile chi2 over T2* (pooled, binomial sigma; other 4 parameters free):")
prof = []
pbest, _, chibest = fit_ramsey(y, sig_bin)
for T in (40, 60, 80, 100, 120, 150, 200, 300, 500, 1000):
    best = None
    for n0 in (0.6, 1.0, 1.5, 2.5):
        for A0 in (0.3, 0.49):
            try:
                p, _, chi2 = fit_ramsey(y, sig_bin, p0=[A0, T, n0, pbest[3], pbest[4]], fix=(1, T))
            except Exception:
                continue
            if best is None or chi2 < best[1]:
                best = (p, chi2)
    prof.append((T, best[1] - chibest, best[0][2]))
    print("     T2* %5d us  dchi2 %6.2f   (best n %.2f)" % (T, best[1] - chibest, best[0][2]))
OUT["ramsey_profile"] = prof

# envelope exponent fixed: the T2*-n trade-off made explicit
print("\n  pooled fit with the envelope exponent n fixed (4 free parameters, 3 dof):")
for nfix in (1.0, 2.0):
    best = None
    for T0 in (50, 100, 200):
        try:
            p, _, chi2 = fit_ramsey(y, sig_bin, p0=[0.49, T0, nfix, pbest[3], pbest[4]], fix=(2, nfix))
        except Exception:
            continue
        if best is None or chi2 < best[1]:
            best = (p, chi2)
    p, chi2 = best
    print("     n = %.0f : T2* %.1f us, delta %.2f kHz, chi2 %.2f (chi2/dof %.2f)"
          % (nfix, p[1], 1000 * p[3], chi2, chi2 / 3))


# echo, per rep and pooled
def ex(t, a, tau, c):
    return a * np.exp(-t / tau) + c


print("\n  Hahn echo, single exponential a exp(-t/tau)+c (3 params, 7 delays):")
for rp in (None, 0, 1):
    ye = series("echo", rp)
    nsh = SA * (2 if rp is None else 1)
    sg = np.sqrt(np.clip(ye * (1 - ye), 1e-4, None) / nsh)
    p, cov = curve_fit(ex, delays, ye, p0=[0.4, 120, 0.6], sigma=sg, absolute_sigma=True,
                       bounds=([0, 1, -0.5], [1.5, 5000, 1.0]), maxfev=20000)
    e = np.sqrt(np.diag(cov)); cr = cov[1, 2] / e[1] / e[2]
    chi2 = float(np.sum(((ye - ex(delays, *p)) / sg) ** 2))
    print("     %-6s tau %6.1f +/- %5.1f us  floor %.3f  corr(tau,floor) %+.2f  chi2/dof %.2f"
          % ("pooled" if rp is None else "rep %d" % rp, p[1], e[1], p[2], cr, chi2 / 4))
    # unweighted, as analyze_batchA.py does
    pu, cu = curve_fit(ex, delays, ye, p0=[ye[0] - ye[-1], 120, ye[-1]],
                       bounds=([0, 1, -0.5], [1.5, 5000, 1.0]), maxfev=20000)
    print("            unweighted (analyze_batchA style): tau %.1f us" % pu[1])
    pf, cf = curve_fit(lambda t, a, tau: ex(t, a, tau, 0.5), delays, ye, p0=[0.5, 150],
                       sigma=sg, absolute_sigma=True, maxfev=20000)
    chif = float(np.sum(((ye - ex(delays, pf[0], pf[1], 0.5)) / sg) ** 2))
    print("            floor fixed at 0.5: tau %.1f +/- %.1f us, chi2/dof %.1f"
          % (pf[1], math.sqrt(cf[1, 1]), chif / 5))

# Bell XY4 fidelity per rep
def corr2(c):
    tot = sum(c.values())
    return sum(v * (-1) ** (k.replace(" ", "").count("1") % 2) for k, v in c.items()) / tot


print("\n  Bell F(t) under XY4, single exponential, per rep:")
for rp in (None, 0, 1):
    ys = []
    for t in A["delays_us"]:
        fr = []
        for rr in ([0, 1] if rp is None else [rp]):
            cdict = {}
            for bs in ("ZZ", "XX", "YY"):
                m = [r for r in A["records"] if r["kind"] == "bell" and r["delay_us"] == t
                     and r["basis"] == bs and r["dd"] and r["rep"] == rr][0]
                cdict[bs] = corr2(m["counts"])
            fr.append(0.25 * (1 + cdict["XX"] - cdict["YY"] + cdict["ZZ"]))
        ys.append(np.mean(fr))
    ys = np.array(ys)
    pu, cu = curve_fit(ex, delays, ys, p0=[ys[0] - ys[-1], 40, ys[-1]],
                       bounds=([0, 1, -0.5], [1.5, 5000, 1.0]), maxfev=20000)
    eu = np.sqrt(np.diag(cu))
    print("     %-6s tau %5.1f +/- %4.1f us  floor %.3f   F(t) = %s"
          % ("pooled" if rp is None else "rep %d" % rp, pu[1], eu[1], pu[2], np.round(ys, 4)))

with open(os.path.join(paths.OUT_REANA, "C7_bootstrap_out.json"), "w") as f:
    json.dump(OUT, f, indent=1, default=float)
print("\nsaved -> C7_bootstrap_out.json")
