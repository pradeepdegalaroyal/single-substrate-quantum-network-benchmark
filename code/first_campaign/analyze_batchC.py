"""Analyze batch C. Teleportation per state and GHZ fidelity vs N, with spreads."""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os
import numpy as np
from scipy.optimize import curve_fit

import exp_lib as L

d = json.load(open(os.path.join(L.RESULTS, "batchC_fidelities.json")))
recs = d["records"]
REPS = d["reps"]
SHOTS = d["shots"]

print("=" * 72)
print("BATCH C  --  job", d["job_id"], " QPU usage", d["usage"], "s, shots", SHOTS,
      ", reps", REPS)
print("=" * 72)

summary = {"job_id": d["job_id"], "usage_s": d["usage"], "shots": SHOTS, "reps": REPS}


def p0(counts):
    tot = sum(counts.values())
    z = sum(v for k, v in counts.items() if k.replace(" ", "")[-1] == "0")
    return z / tot


# ---------- teleportation ----------
print("\nE1 teleport-and-invert fidelity, mean over %d submissions" % REPS)
tel = {}
for st in ("0", "1", "+", "-", "+i", "-i"):
    vals = [p0(r["counts"]) for r in recs if r["kind"] == "teleport" and r["state"] == st]
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    shot = L.binom_se(m, SHOTS * len(vals))
    tot = float(np.sqrt(sd ** 2 + shot ** 2))
    tel[st] = {"mean": m, "run_sd": sd, "shot_se": shot, "err": tot, "vals": vals}
    print("   |%-2s>  F = %.4f +/- %.4f   (run sd %.4f, shot %.4f)" % (st, m, tot, sd, shot))

allv = [v for st in tel for v in tel[st]["vals"]]
mean_all = float(np.mean(allv))
# per-submission mean, then spread across submissions
per_rep = []
for rep in range(REPS):
    vv = [p0(r["counts"]) for r in recs if r["kind"] == "teleport" and r["rep"] == rep]
    per_rep.append(float(np.mean(vv)))
sd_rep = float(np.std(per_rep, ddof=1)) if len(per_rep) > 1 else 0.0
print("   six-state mean F = %.4f +/- %.4f  (across-submission sd)" % (mean_all, sd_rep))
print("   classical teleportation bound = 0.6667")
summary["teleport"] = {"per_state": tel, "mean": mean_all, "mean_sd": sd_rep,
                       "per_rep_mean": per_rep}

# ---------- GHZ fidelity ----------
print("\nE2 GHZ fidelity vs party count, Monz estimator F = (P_pop + C)/2")
ghz = {}
for n in d["ghz_Ns"]:
    fids = []
    for rep in range(REPS):
        pr = [r for r in recs if r["kind"] == "ghz_pop" and r["N"] == n and r["rep"] == rep]
        if not pr:
            continue
        c = pr[0]["counts"]
        tot = sum(c.values())
        z = "0" * n
        o = "1" * n
        ppop = sum(v for k, v in c.items() if k.replace(" ", "")[-n:] in (z, o)) / tot

        pts = sorted([r for r in recs if r["kind"] == "ghz_parity" and r["N"] == n
                      and r["rep"] == rep], key=lambda r: r["k"])
        phis = np.array([r["phi"] for r in pts])
        par = []
        for r in pts:
            cc = r["counts"]
            t2 = sum(cc.values())
            s = sum(v * (-1) ** (k.replace(" ", "")[-n:].count("1") % 2)
                    for k, v in cc.items())
            par.append(s / t2)
        par = np.array(par)

        def f(x, amp, ph, off):
            return amp * np.cos(n * x + ph) + off
        try:
            p, _ = curve_fit(f, phis, par, p0=[max(abs(par).max(), 0.05), 0.0, 0.0],
                             maxfev=20000)
            C = abs(p[0])
        except Exception:
            C = float(abs(par).max())
        fids.append(0.5 * (ppop + C))

    m = float(np.mean(fids))
    sd = float(np.std(fids, ddof=1)) if len(fids) > 1 else 0.0
    ghz[str(n)] = {"mean": m, "sd": sd, "vals": fids}
    flag = "  <-- above 0.5 witness" if m - 2 * sd > 0.5 else "  <-- NOT resolved above 0.5"
    print("   N=%d   F = %.4f +/- %.4f%s" % (n, m, sd, flag))

summary["ghz"] = ghz

# transpiled resource counts (reviewer #36)
print("\nTranspiled resources per GHZ preparation")
res = {}
for n in d["ghz_Ns"]:
    r = next((x for x in recs if x["kind"] == "ghz_pop" and x["N"] == n), None)
    if r:
        res[str(n)] = {"depth": r["depth"], "two_qubit_gates": r["n2q"], "layout": r["layout"]}
        print("   N=%d  depth %-4d  2q gates %-4d  qubits %s" % (n, r["depth"], r["n2q"], r["layout"]))
summary["ghz_resources"] = res

tr = next((x for x in recs if x["kind"] == "teleport"), None)
if tr:
    summary["teleport_resources"] = {"depth": tr["depth"], "two_qubit_gates": tr["n2q"],
                                     "layout": tr["layout"]}
    print("   teleportation  depth %d  2q gates %d  qubits %s"
          % (tr["depth"], tr["n2q"], tr["layout"]))

L.save("batchC_summary.json", summary)
