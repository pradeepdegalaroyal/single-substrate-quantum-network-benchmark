"""C2e: six-state ensemble-average teleportation fidelity vs the classical 2/3 bound,
with resampling that keeps the six input states fixed (reviewer C2 and C7)."""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = json.load(open(os.path.join(paths.FIRST,
                                "batchC_fidelities.json")))
SH = d["shots"]; ST = ["0", "1", "+", "-", "+i", "-i"]
def p0(c):
    return sum(v for k, v in c.items() if k.replace(" ", "")[-1] == "0") / sum(c.values())
R = sorted({r["rep"] for r in d["records"] if r["kind"] == "teleport"})
F = np.array([[p0(next(r["counts"] for r in d["records"] if r["kind"] == "teleport"
                       and r["state"] == s and r["rep"] == k)) for k in R] for s in ST])  # [state, rep]
print("job", d["job_id"], " shots", SH, " reps", len(R))
for s, row in zip(ST, F): print("  |%-2s> " % s, np.round(row, 6), " mean %.6f" % row.mean())
Fbar = F.mean(); print("ensemble average (equal weights, 6 states) = %.6f" % Fbar)
rng = np.random.default_rng(20261129); B = 200000; nS, nR = F.shape

# (1) stratified: within each state resample reps with replacement
idx = rng.integers(0, nR, size=(B, nS, nR))
b1 = np.take_along_axis(np.broadcast_to(F, (B, nS, nR)), idx, axis=2).mean(axis=(1, 2))
# (2) block: resample whole reps (all six states of a rep together; keeps shared conditions)
ridx = rng.integers(0, nR, size=(B, nR))
b2 = F[:, ridx].mean(axis=(0, 2))
# (3) stratified two-level: (1) plus binomial shot resampling of each chosen execution
pick = np.take_along_axis(np.broadcast_to(F, (B, nS, nR)), idx, axis=2)
b3 = (rng.binomial(SH, pick) / SH).mean(axis=(1, 2))
# (4) naive pooled (as in the manuscript): 18 executions interchangeable
flat = F.ravel(); b4 = flat[rng.integers(0, flat.size, size=(B, flat.size))].mean(axis=1)

for name, b in (("stratified by state, reps resampled", b1),
                ("rep-block (whole job copy) resampled", b2),
                ("stratified + binomial shots", b3),
                ("naive pooled 18 (manuscript method)", b4)):
    lo, hi = np.percentile(b, [2.5, 97.5])
    print("%-40s sd %.5f  95%% [%.4f, %.4f]   (Fbar-2/3)/sd = %.0f" %
          (name, b.std(ddof=1), lo, hi, (Fbar - 2 / 3) / b.std(ddof=1)))
# analytic: per-state between-rep variance / nR, summed with weights 1/36
se_an = np.sqrt((F.var(axis=1, ddof=1) / nR).sum()) / nS
rep_means = F.mean(axis=0); se_rep = rep_means.std(ddof=1) / np.sqrt(nR)
print("analytic stratified SE = %.5f ; SE from 3 rep means (sd/sqrt3) = %.5f ; sd of rep means = %.5f"
      % (se_an, se_rep, rep_means.std(ddof=1)))
print("rep means:", np.round(rep_means, 6))
print("min single state %.4f ; margin of ensemble over 2/3 = %.4f" % (F.mean(axis=1).min(), Fbar - 2 / 3))
