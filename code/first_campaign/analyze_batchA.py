"""Analyze batch A. Fits T2*, T2 echo, and Bell fidelity decay bare vs XY4 DD."""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os
import numpy as np
from scipy.optimize import curve_fit

import exp_lib as L

d = json.load(open(os.path.join(L.RESULTS, "batchA_coherence.json")))
recs = d["records"]
delays = d["delays_us"]


def p0_1q(counts):
    tot = sum(counts.values())
    z = sum(v for k, v in counts.items() if k.replace(" ", "")[-1] == "0")
    return z / tot, tot


def corr_2q(counts):
    """<Z1 Z2> style parity from a 2-bit register."""
    tot = sum(counts.values())
    s = 0
    for k, v in counts.items():
        b = k.replace(" ", "")
        par = (-1) ** (b.count("1") % 2)
        s += par * v
    return s / tot, tot


def collect(kind, **filt):
    out = {}
    for r in recs:
        if r["kind"] != kind:
            continue
        if any(r.get(k) != v for k, v in filt.items()):
            continue
        out.setdefault(r["delay_us"], []).append(r)
    return out


def expfit(x, y, guess_tau):
    def f(t, a, tau, c):
        return a * np.exp(-t / tau) + c
    try:
        p, cov = curve_fit(f, x, y, p0=[y[0] - y[-1], guess_tau, y[-1]],
                           maxfev=20000, bounds=([0, 1, -0.5], [1.5, 5000, 1.0]))
        err = np.sqrt(np.diag(cov))
        return p, err
    except Exception as e:
        return None, None


print("=" * 66)
print("BATCH A  --  coherence reconciliation on ibm_fez, qubits", d["bell_qubits"])
print("job", d["job_id"], " QPU usage", d["usage"], "s")
print("=" * 66)

summary = {"job_id": d["job_id"], "qubits": d["bell_qubits"], "usage_s": d["usage"]}

# ---- single qubit Ramsey and echo ----
for kind, guess in (("ramsey", 60.0), ("echo", 120.0)):
    g = collect(kind)
    xs, ys, es = [], [], []
    for t in delays:
        vals = [p0_1q(r["counts"])[0] for r in g[t]]
        n = p0_1q(g[t][0]["counts"])[1]
        xs.append(t); ys.append(float(np.mean(vals)))
        shot = L.binom_se(np.mean(vals), n * len(vals))
        spread = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        es.append(float(np.sqrt(shot ** 2 + spread ** 2)))
    p, err = expfit(np.array(xs), np.array(ys), guess)
    label = "T2* (Ramsey, no echo)" if kind == "ramsey" else "T2  (Hahn echo)"
    if p is not None:
        print("\n%-24s tau = %6.1f +/- %4.1f us   floor %.3f" % (label, p[1], err[1], p[2]))
        summary[kind] = {"tau_us": float(p[1]), "tau_err_us": float(err[1]),
                         "floor": float(p[2]), "x": xs, "y": ys, "yerr": es}
    for t, y, e in zip(xs, ys, es):
        print("     %5.0f us  P(0) = %.4f +/- %.4f" % (t, y, e))

# ---- Bell fidelity, bare vs DD ----
for dd in (False, True):
    xs, ys, es = [], [], []
    for t in delays:
        fid_reps = []
        for rep in range(d["reps"]):
            c = {}
            for basis in ("ZZ", "XX", "YY"):
                m = [r for r in recs if r["kind"] == "bell" and r["delay_us"] == t
                     and r["basis"] == basis and r["dd"] == dd and r["rep"] == rep]
                if m:
                    c[basis] = corr_2q(m[0]["counts"])[0]
            if len(c) == 3:
                fid_reps.append(0.25 * (1 + c["XX"] - c["YY"] + c["ZZ"]))
        if not fid_reps:
            continue
        xs.append(t); ys.append(float(np.mean(fid_reps)))
        spread = float(np.std(fid_reps, ddof=1)) if len(fid_reps) > 1 else 0.0
        es.append(max(spread, 0.005))
    p, err = expfit(np.array(xs), np.array(ys), 40.0)
    tag = "Bell F(t) with XY4 DD" if dd else "Bell F(t) bare idle"
    if p is not None:
        print("\n%-24s tau = %6.1f +/- %4.1f us   floor %.3f" % (tag, p[1], err[1], p[2]))
        summary["bell_dd" if dd else "bell_bare"] = {
            "tau_us": float(p[1]), "tau_err_us": float(err[1]), "floor": float(p[2]),
            "x": xs, "y": ys, "yerr": es}
    for t, y, e in zip(xs, ys, es):
        print("     %5.0f us  F = %.4f +/- %.4f" % (t, y, e))

L.save("batchA_summary.json", summary)
