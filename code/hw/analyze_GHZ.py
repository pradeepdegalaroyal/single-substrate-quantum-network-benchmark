"""GHZ group (X5, X6, X7): headline quantities of C6 Sec 4 and C3a.

  python -I analyze_GHZ.py [--dry | --ideal | files...]

X5  per-qubit assignment p(1|0), p(0|1) from the marginals of the 17 patterns (12 qubits read
    together); pattern-correct fraction; correlated-readout factor
    P(all correct)/prod(marginal correct) per pattern.
X7  per N: P_pop, parity fit E = a cos N phi + b sin N phi + c (C3_ghz_phase.linfit) on the
    [0, 2 pi) grid -> C = hypot(a,b), theta = atan2(b,a), F_fixed = (P + a)/2, F_max = (P + C)/2;
    readout-corrected: P by tensor inversion of the N-bit marginal (clipped, renormalised),
    C / prod(1 - p01 - p10).
X6  same per configuration; eps_ctx from y_k = ln F_gates(k) - ln F_delay(T_k) = 2k ln(1-eps)
    (k = 2, 4, 8 matched; k = 1 against the delay curve interpolated between t=0 (X7 N=4) and T_2),
    LSQ through the origin; idle rates gamma (bare, XY4) from ln F vs T.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _alib as A
from C3_ghz_phase import linfit

RO_QUBITS = [127, 137, 147, 2, 21, 22, 23, 16, 3, 4, 5, 6]


def bits_lsb(k):
    return [int(c) for c in k.replace(" ", "")[::-1]]          # index i = clbit i


def readout(R):
    pats = [r for r in R if r["kind"] == "readout"]
    nq = len(RO_QUBITS)
    e = np.zeros((nq, 2)); t = np.zeros((nq, 2))
    exact, corrf = [], []
    for r in pats:
        p = r["params"]["pattern"]
        c = r["counts"]["c"]; tot = sum(c.values())
        allok = 0; marg_ok = np.zeros(nq)
        for k, v in c.items():
            b = bits_lsb(k)
            ok = [b[i] == p[i] for i in range(nq)]
            allok += v * all(ok)
            for i in range(nq):
                t[i, p[i]] += v; e[i, p[i]] += v * (not ok[i]); marg_ok[i] += v * ok[i]
        exact.append(allok / tot)
        corrf.append((allok / tot) / float(np.prod(marg_ok / tot)))
    pe = e / np.maximum(t, 1)
    return {"p10": pe[:, 0].tolist(), "p01": pe[:, 1].tolist(),    # p(1|0), p(0|1)
            "pattern_exact": exact, "corr_factor": corrf}


def ghz_terms(pop, par, n, ro=None, layout=None):
    c = pop["counts"]["c"]; tot = sum(c.values())
    P = sum(v for k, v in c.items() if k in ("0" * n, "1" * n)) / tot
    ph = np.array([r["params"]["phi"] for r in par])
    E = []; w = []
    for r in par:
        cc = r["counts"]["c"]; s = sum(cc.values())
        e = sum(v * (-1) ** (k.count("1") % 2) for k, v in cc.items()) / s
        E.append(e); w.append(s / max(1 - e * e, 1e-3))
    coef, cov = linfit(ph, np.array(E), np.array(w), n)
    a, b = coef[0], coef[1]
    C = float(math.hypot(a, b)); th = float(math.atan2(b, a))
    o = {"P": P, "a": float(a), "b": float(b), "C": C, "theta": th, "offset": float(coef[2]),
         "F_fixed": (P + a) / 2, "F_max": (P + C) / 2, "C_se": float(math.sqrt(max(cov[0, 0], cov[1, 1])))}
    if ro is not None and layout is not None:
        idx = [RO_QUBITS.index(q) for q in layout]
        p10 = np.array(ro["p10"])[idx]; p01 = np.array(ro["p01"])[idx]
        M = np.array([[1.0]])
        for i in reversed(range(n)):      # kron order: clbit n-1 ... clbit 0 (bitstring order)
            Mi = np.array([[1 - p10[i], p01[i]], [p10[i], 1 - p01[i]]])
            M = np.kron(M, Mi)
        v = np.zeros(2 ** n)
        for k, cnt in c.items():
            v[int(k, 2)] += cnt / tot
        q = np.clip(np.linalg.solve(M, v), 0, None); q /= q.sum()
        Pc = float(q[0] + q[-1]); Cc = C / float(np.prod(1 - p10 - p01))
        o.update(P_corr=Pc, C_corr=Cc, F_max_corr=(Pc + Cc) / 2)
    return o


def analyse(jobs):
    out = {"jobs": []}
    for d in jobs:
        R = d["records"]
        ro = readout(R)
        j = {"file": d["_file"], "readout": ro, "x7": {}, "x6": {}}
        for n in (2, 4, 6, 8):
            pop = [r for r in R if r["id"] == "GHZ_x7_N%d_pop" % n][0]
            par = sorted([r for r in R if r["kind"] == "ghz_parity" and r["params"]["N"] == n],
                         key=lambda r: r["params"]["phi"])
            j["x7"][n] = ghz_terms(pop, par, n, ro, pop["layout"])
        cfg = sorted({(r["params"]["arm"], r["params"]["k"]) for r in R if r["kind"].startswith("x6")})
        for arm, k in cfg:
            pop = [r for r in R if r["kind"] == "x6_pop" and r["params"]["arm"] == arm and r["params"]["k"] == k][0]
            par = sorted([r for r in R if r["kind"] == "x6_parity" and r["params"]["arm"] == arm
                          and r["params"]["k"] == k], key=lambda r: r["params"]["phi"])
            t = ghz_terms(pop, par, 4, ro, pop["layout"]); t["T_k_ns"] = pop["params"]["T_k_ns"]
            j["x6"]["%s%d" % (arm, k)] = t
        F0 = j["x7"][4]["F_max"]
        x6 = j["x6"]
        ks, ys = [], []
        for k in (2, 4, 8):
            ks.append(k); ys.append(math.log(x6["gates%d" % k]["F_max"]) - math.log(x6["delay%d" % k]["F_max"]))
        t1, t2 = x6["gates1"]["T_k_ns"], x6["delay2"]["T_k_ns"]
        lnd1 = math.log(F0) + (math.log(x6["delay2"]["F_max"]) - math.log(F0)) * t1 / t2
        ks.append(1); ys.append(math.log(x6["gates1"]["F_max"]) - lnd1)
        xk = 2 * np.array(ks, float); yk = np.array(ys)
        slope = float(xk @ yk / (xk @ xk))
        j["eps_ctx"] = 1 - math.exp(slope)
        for arm, kk in (("delay", (2, 4, 8)), ("xy4", (4, 8))):
            T = np.array([0] + [x6["%s%d" % (arm, k)]["T_k_ns"] for k in kk], float) / 1000
            y = np.array([math.log(F0)] + [math.log(x6["%s%d" % (arm, k)]["F_max"]) for k in kk])
            j["gamma_" + arm + "_per_us"] = float(-np.polyfit(T, y, 1)[0])
        cal = d["calibration_snapshot"]["two_qubit"]
        lay = [21, 22, 23, 16]
        j["e_cal_mean"] = float(np.mean([(cal.get("%d_%d" % (a, b)) or cal.get("%d_%d" % (b, a)))["error"]
                                         for a, b in zip(lay[:-1], lay[1:])]))
        out["jobs"].append(j)
    for n in (2, 4, 6, 8):
        for k in ("F_max", "F_fixed", "theta", "C", "P", "F_max_corr"):
            out["x7_N%d_%s" % (n, k)] = A.mean_sd([j["x7"][n][k] for j in out["jobs"]])
    out["eps_ctx"] = A.mean_sd([j["eps_ctx"] for j in out["jobs"]])
    return out


def report(o):
    for i, j in enumerate(o["jobs"]):
        ro = j["readout"]
        print("job %d %s" % (i + 1, j["file"]))
        print("  X5 p(1|0): " + " ".join("%d:%.4f" % (q, v) for q, v in zip(RO_QUBITS, ro["p10"])))
        print("  X5 p(0|1): " + " ".join("%d:%.4f" % (q, v) for q, v in zip(RO_QUBITS, ro["p01"])))
        print("  X5 pattern exact min %.4f ; correlated factor range %.4f-%.4f"
              % (min(ro["pattern_exact"]), min(ro["corr_factor"]), max(ro["corr_factor"])))
        for n, t in j["x7"].items():
            print("  X7 N=%d  P %.4f  C %.4f  theta %+.4f  F_fixed %.4f  F_max %.4f | corrected P %.4f C %.4f F %.4f"
                  % (n, t["P"], t["C"], t["theta"], t["F_fixed"], t["F_max"], t["P_corr"], t["C_corr"], t["F_max_corr"]))
        for c, t in j["x6"].items():
            print("  X6 %-7s T_k %5d ns  P %.4f  C %.4f  theta %+.3f  F_max %.4f" % (c, t["T_k_ns"], t["P"], t["C"], t["theta"], t["F_max"]))
        print("  X6 eps_ctx %.5f (calibrated chain mean %.5f, ratio %.2f); gamma delay %.4f /us, XY4 %.4f /us"
              % (j["eps_ctx"], j["e_cal_mean"], j["eps_ctx"] / j["e_cal_mean"], j["gamma_delay_per_us"], j["gamma_xy4_per_us"]))
    print("ACROSS %d JOBS (mean, between-job sd):" % len(o["jobs"]))
    for k, v in o.items():
        if k != "jobs":
            print("  %-20s %.4f  sd %.4f" % (k, *v))


if __name__ == "__main__":
    report(analyse(A.load("GHZ", sys.argv[1:])))
