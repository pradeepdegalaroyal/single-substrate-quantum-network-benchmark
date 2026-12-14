"""C5c (variant) -- storage windows with the consistent finite-key bound of Section 8.

Reuses ell_G18_practical() from C4_finite_key.py (Grasselli et al. 2018 min-entropy
bound with eps_tot = 1e-10, eps_EC = 1e-15, practical one-way code f = 1.16 sent to
all Bobs, leakage f n max_i h(Q_A,Bi), Alice = circuit qubit 0). This fixes the
epsilon inconsistency C4 found in the manuscript's gamma (equivalent to eps = 1e-5).

For speed in the bootstrap, the epsilon split (eps_PE, eps_PA) is optimised once per
block size at the delay-0 bare values and then held fixed; any fixed admissible split
gives a valid (possibly slightly loose) bound. Point estimates use the fully optimised
C4 function and are printed for comparison.

Blocks: n = m_X = 4096 (collected per delay point), 1e4 and 1e6 (projection with the
measured error rates held fixed). PROJECTED key lengths under a stationary i.i.d.
assumption (see Section 8 of the article); EC/PA were not executed.

Run: python -I C5_windows_C4bound.py
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import C4_finite_key as C4  # noqa: E402  (has a __main__ guard; import is side-effect free)

RES = paths.FIRST
B = json.load(open(os.path.join(RES, "batchB_t5_dense.json")))
RNG = np.random.default_rng(5)
NBOOT = 2000
EPS_TOT, EPS_EC, F = 1e-10, 1e-15, 1.16
SIZES = (float("inf"), 4096, 10_000, 1_000_000)   # inf = asymptotic, f = 1, worst recipient vs Alice
DELAYS, REPS = B["delays_us"], B["reps"]
CONDS = [(N, dd) for N in B["Ns"] for dd in (False, True)]


def hv(x):
    x = np.asarray(x, float)
    y = np.where((x > 0) & (x < 0.5),
                 -np.clip(x, 1e-15, 1) * np.log2(np.clip(x, 1e-15, 1))
                 - (1 - x) * np.log2(np.clip(1 - x, 1e-15, 1)), 0.0)
    return np.where(x >= 0.5, 1.0, y)


def round_ns(t, g=64):
    return 0 if t <= 0 else int(round(t / g) * g)


def prog_us(us, dd):
    ns = round_ns(us * 1000.0)
    if dd and ns > 0:
        ns = 4 * round_ns(ns / 4.0)
    return ns / 1000.0


TAB = {}
for N in B["Ns"]:
    outs = [format(i, "0%db" % N) for i in range(2 ** N)]
    # Alice = circuit qubit 0 = last character of the Qiskit bitstring
    dis = np.array([[1.0 if b[-1 - j] != b[-1] else 0.0 for j in range(1, N)] for b in outs])
    par = np.array([(-1) ** (b.count("1") % 2) for b in outs], float)
    TAB[N] = (outs, dis, par)

DATA = {}
for r in B["records"]:
    N = r["N"]; outs = TAB[N][0]
    v = np.zeros(2 ** N)
    for k_, c in r["counts"].items():
        v[outs.index(k_.replace(" ", "")[-N:])] += c
    DATA[(N, r["dd"], r["delay_us"], r["basis"], r["rep"])] = v


def qs(N, vz, vx):
    _, dis, par = TAB[N]
    return (vz / vz.sum()) @ dis, (1 - (vx / vx.sum()) @ par) / 2


# fixed epsilon split per block size (optimised at N=3 bare delay 0)
SPLIT = {}
qab0, qx0 = qs(3, sum(DATA[(3, False, 0, "Z", r)] for r in range(REPS)),
               sum(DATA[(3, False, 0, "X", r)] for r in range(REPS)))
for n in SIZES[1:]:
    _, info = C4.ell_G18_practical(3, n, n, qx0, list(qab0), EPS_TOT, EPS_EC, F)
    SPLIT[n] = info


def frac_fixed(N, n, qab, qx):
    if math.isinf(n):
        return float(1 - hv(qx) - hv(np.max(qab)))
    i = SPLIT[n]
    v = n * (1 - hv(qx + i["dX"])) - F * n * hv(np.max(qab)) \
        - math.log2(2 * (N - 1) / EPS_EC) - 2 * math.log2(1 / (2 * i["eps_PA"]))
    return float(v) / n


def first_cross(x, y):
    if y[0] <= 0:
        return 0.0
    for i in range(len(x) - 1):
        if y[i] > 0 >= y[i + 1]:
            return x[i] + y[i] / (y[i] - y[i + 1]) * (x[i + 1] - x[i])
    return float("nan")


def crossings(sample):
    out = {}
    for N, dd in CONDS:
        x = [prog_us(u, dd) for u in DELAYS]
        q = [qs(N, sample(N, dd, u, "Z"), sample(N, dd, u, "X")) for u in DELAYS]
        for n in SIZES:
            y = [frac_fixed(N, n, a, c) for a, c in q]
            out[(N, dd, n)] = (first_cross(x, y), y)
    return out


def point(N, dd, u, b):
    return sum(DATA[(N, dd, u, b, r)] for r in range(REPS))


def boot(N, dd, u, b):
    tot = 0
    for r in RNG.integers(0, REPS, REPS):
        v = DATA[(N, dd, u, b, r)]
        tot = tot + RNG.multinomial(int(v.sum()), v / v.sum())
    return tot


P = crossings(point)
print("Fixed eps split per n:", {n: {k: float("%.3g" % v) for k, v in SPLIT[n].items()} for n in SIZES[1:]})
print("\nPer-point key fraction (C4 bound, fixed split); [fully optimised C4 value at delay 0]")
for N, dd in CONDS:
    for n in SIZES:
        y = P[(N, dd, n)][1]
        qa, qx = qs(N, point(N, dd, 0, "Z"), point(N, dd, 0, "X"))
        if math.isinf(n):
            print("  N=%d %-4s n=inf      " % (N, "XY4" if dd else "bare") + " ".join("%+.3f" % v for v in y)); continue
        l_opt, _ = C4.ell_G18_practical(N, n, n, qx, list(qa), EPS_TOT, EPS_EC, F)
        print("  N=%d %-4s n=%-8d " % (N, "XY4" if dd else "bare", n)
              + " ".join("%+.3f" % v for v in y) + "   [opt d0: %+.4f, ell=%d]" % (l_opt / n, l_opt))

BS = {k: [] for k in P}
for _ in range(NBOOT):
    for k, (c, _) in crossings(boot).items():
        BS[k].append(c)

res = {}
print("\nZero crossings (us): point | bootstrap median [95%]")
for N, dd in CONDS:
    for n in SIZES:
        a = np.array(BS[(N, dd, n)], float); ok = ~np.isnan(a)
        lo, med, hi = np.percentile(a[ok], [2.5, 50, 97.5])
        print("  N=%d %-4s n=%-8s %5.2f | %5.2f [%5.2f, %5.2f]  nan=%.2f"
              % (N, "XY4" if dd else "bare", n, P[(N, dd, n)][0], med, lo, hi, 1 - ok.mean()))
        res["N%d_%s_n%s" % (N, "dd" if dd else "bare", n)] = dict(
            point=P[(N, dd, n)][0], med=med, lo95=lo, hi95=hi, rates=P[(N, dd, n)][1])
print("\nOrdering P(cross N3 > N4):")
for dd in (False, True):
    for n in SIZES:
        a = np.nan_to_num(np.array(BS[(3, dd, n)]), nan=99); b = np.nan_to_num(np.array(BS[(4, dd, n)]), nan=99)
        d = a - b
        print("  %-4s n=%-8s P=%.3f  diff %+.2f [%+.2f, %+.2f]" % ("XY4" if dd else "bare", n,
              np.mean(a > b), np.median(d), *np.percentile(d, [2.5, 97.5])))
json.dump(res, open(os.path.join(paths.OUT_REANA, "C5_windows_final_out.json"), "w"), indent=1, default=float)
