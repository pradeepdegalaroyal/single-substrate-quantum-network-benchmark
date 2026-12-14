"""C5c -- storage windows with finite-key penalties and bootstrap uncertainty.

Data: data/first_campaign/batchB_t5_dense.json
      (job FC1_batchB; N in {3,4}; bare and XY4; delays 0..20 us;
       2 repetitions x 2048 shots per basis per point, both reps inside ONE job).

Per point the collected blocks are n = 4096 Z rounds (key) and k = 4096 X rounds
(test). Bit error Qz = mean pairwise disagreement with the reference member,
which (as in analyze_batchB.py) is bitstring character 0 = the HIGHEST-index
circuit qubit (Qiskit little-endian), i.e. the last party of the CX chain
(paper definition); variant Qz_max = worst single recipient against that same
reference. C5_windows_C4bound.py instead uses circuit qubit 0 as Alice, as C4 does. Phase error
Qx = (1 - <X^N>)/2.

Rates (per round of the key block):
  R_inf   = 1 - h(Qx) - h(Qz)                       (paper, f = 1)
  R_inf_f = 1 - h(Qx) - f h(Qz),  f = 1.16
  R_fk(n) = ell(n, k=n)/n with the manuscript Eq. (finitekey):
            ell = n[1-h(Qx+gamma)] - f h(Qz) n - log2(2/eps_cor) - 2 log2(1/(2 eps_PA))
            gamma = Serfling, eps_PE = eps_PA = 1e-10, eps_cor = 1e-15 (manuscript values).
  For n = 1e4 and 1e6 the measured error rates are held fixed (projection).
  Phase error enters as min(Qx, 1-Qx) so that the finite formula has the same
  symmetry as h() in R_inf (a known, calibrated frame flip). This only matters
  where the rate is already negative.

The bound is implemented here because code/reanalysis/C4_finite_key.py
did not exist when this script was written; it is the manuscript's own bound
and reproduces 718 / 745 bits at delay 0.

Uncertainty: hierarchical bootstrap (B = 4000). Per replicate and per
(N, condition, delay, basis): draw 2 reps with replacement, then resample
each drawn rep's 2048 shots multinomially, pool. A second run resamples shots
only. Crossings: first sign change, linear interpolation in programmed delay
(64 ns-rounded, as in step3_t5_dense.py). Interpolation systematic: also
interpolate Qz, Qx linearly and solve on a 10 ns grid.

Run:  python -I C5_windows.py
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = paths.FIRST
B = json.load(open(os.path.join(RES, "batchB_t5_dense.json")))
RNG = np.random.default_rng(20261129)
NBOOT = 4000
F = 1.16
EPE, EPA, ECOR = 1e-10, 1e-10, 1e-15
SEC = math.log2(2 / ECOR) + 2 * math.log2(1 / (2 * EPA))


def h(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def serfling(n, k, eps=EPE):
    return math.sqrt((n + k) * (k + 1) * math.log(1 / eps) / (2 * k * k * n))


def r_inf(qz, qx):
    return 1 - h(qx) - h(qz)


def r_inf_f(qz, qx):
    return 1 - h(qx) - F * h(qz)


def r_fk(qz, qx, n):
    e = np.minimum(qx, 1 - qx)
    up = np.minimum(e + serfling(n, n), 0.5)
    return (n * (1 - h(up)) - F * h(qz) * n - SEC) / n


def round_ns(t, g=64):
    return 0 if t <= 0 else int(round(t / g) * g)


def prog_delay_us(us, dd):
    ns = round_ns(us * 1000.0)
    if dd and ns > 0:
        ns = 4 * round_ns(ns / 4.0)  # XY4 free-evolution total (pulses excluded)
    return ns / 1000.0


_TAB = {}


def outcome_tables(N):
    """Map each N-bit outcome to (Z-disagreement per recipient, X parity)."""
    if N not in _TAB:
        outs = [format(i, "0%db" % N) for i in range(2 ** N)]
        dis = np.array([[1.0 if b[j] != b[0] else 0.0 for j in range(1, N)] for b in outs])
        par = np.array([(-1) ** (b.count("1") % 2) for b in outs], float)
        _TAB[N] = (outs, dis, par)
    return _TAB[N]


DATA = {}
for r in B["records"]:
    N = r["N"]
    outs, _, _ = outcome_tables(N)
    v = np.zeros(2 ** N)
    for k_, c in r["counts"].items():
        b = k_.replace(" ", "")[-N:]
        v[outs.index(b)] += c
    DATA[(N, r["dd"], r["delay_us"], r["basis"], r["rep"])] = v

DELAYS = B["delays_us"]
REPS = B["reps"]
SHOTS = B["shots"]
CONDS = [(N, dd) for N in B["Ns"] for dd in (False, True)]


def q_from(N, vz, vx):
    _, dis, par = outcome_tables(N)
    pz = vz / vz.sum(); px = vx / vx.sum()
    per = pz @ dis                      # disagreement of each recipient
    return per.mean(), per.max(), (1 - px @ par) / 2, per


def first_cross(x, y):
    if y[0] <= 0:
        return 0.0
    for i in range(len(x) - 1):
        if y[i] > 0 >= y[i + 1]:
            return x[i] + y[i] / (y[i] - y[i + 1]) * (x[i + 1] - x[i])
    return np.nan  # not reached inside the scan


def cross_via_q(x, qz, qx, fn):
    xf = np.arange(x[0], x[-1] + 1e-9, 0.01)
    y = fn(np.interp(xf, x, qz), np.interp(xf, x, qx))
    return first_cross(xf, y)


RATES = {"R_inf": lambda qz, qx: r_inf(qz, qx),
         "R_inf_f": lambda qz, qx: r_inf_f(qz, qx),
         "R_fk_4096": lambda qz, qx: r_fk(qz, qx, 4096),
         "R_fk_1e4": lambda qz, qx: r_fk(qz, qx, 10_000),
         "R_fk_1e6": lambda qz, qx: r_fk(qz, qx, 1_000_000)}


def curves(sample):
    out = {}
    for N, dd in CONDS:
        x = np.array([prog_delay_us(u, dd) for u in DELAYS])
        qz, qzm, qx = [], [], []
        for u in DELAYS:
            a, b, c, _ = q_from(N, sample(N, dd, u, "Z"), sample(N, dd, u, "X"))
            qz.append(a); qzm.append(b); qx.append(c)
        out[(N, dd)] = (x, np.array(qz), np.array(qzm), np.array(qx))
    return out


def point_sample(N, dd, u, basis):
    return sum(DATA[(N, dd, u, basis, r)] for r in range(REPS))


def boot_sample(rep_level):
    def s(N, dd, u, basis):
        reps = RNG.integers(0, REPS, REPS) if rep_level else range(REPS)
        tot = 0
        for r in reps:
            v = DATA[(N, dd, u, basis, r)]
            tot = tot + RNG.multinomial(int(v.sum()), v / v.sum())
        return tot
    return s


def crossings(cv, qkey):
    res = {}
    for cond, (x, qz, qzm, qx) in cv.items():
        q = qz if qkey == "mean" else qzm
        for name, fn in RATES.items():
            res[(cond, name)] = first_cross(x, fn(q, qx))
    return res


# ---- point estimates ----------------------------------------------------
P = curves(point_sample)
print("=" * 96)
print("Per-point error rates and rates (pooled over 2 reps; n = k = %d per point)" % (REPS * SHOTS))
print("=" * 96)
table_pts = {}
for (N, dd), (x, qz, qzm, qx) in P.items():
    print("\nN=%d %s" % (N, "XY4" if dd else "bare"))
    print("  delay  prog_us  Qz_mean  Qz_max   Qx     R_inf   R_inf_f  R_fk4096  R_fk1e4  R_fk1e6  | R_fk4096(Qz_max)")
    for i, u in enumerate(DELAYS):
        row = [float(RATES[k](qz[i], qx[i])) for k in RATES]
        print("  %4.0f   %6.3f   %.4f   %.4f  %.4f  %+.3f   %+.3f    %+.3f    %+.3f   %+.3f  | %+.3f"
              % (u, x[i], qz[i], qzm[i], qx[i], *row, r_fk(qzm[i], qx[i], 4096)))
        table_pts["N%d_%s_%g" % (N, "dd" if dd else "bare", u)] = dict(
            prog_us=float(x[i]), Qz=float(qz[i]), Qz_max=float(qzm[i]), Qx=float(qx[i]),
            **{k: v for k, v in zip(RATES, row)})
print("\nPer-recipient bit error at zero delay (vs member 0):")
for N in (3, 4):
    for dd in (False, True):
        _, _, _, per = q_from(N, point_sample(N, dd, 0, "Z"), point_sample(N, dd, 0, "X"))
        print("  N=%d %-4s " % (N, "XY4" if dd else "bare"), " ".join("%.4f" % p for p in per))
print("Delay-0 finite-key length at n=k=4096 (check vs paper 718 / 745):")
for N in (3, 4):
    x, qz, qzm, qx = P[(N, False)]
    print("  N=%d  ell = %.0f bits (Qz_mean)   %.0f bits (Qz_max)"
          % (N, math.floor(4096 * r_fk(qz[0], qx[0], 4096)), math.floor(4096 * r_fk(qzm[0], qx[0], 4096))))

C0m = crossings(P, "mean"); C0x = crossings(P, "max")
paper = {}
for N, dd in CONDS:
    x = np.array(DELAYS, float)
    ys = []
    for u in DELAYS:
        vals = []
        for r in range(REPS):
            a, _, c, _ = q_from(N, DATA[(N, dd, u, "Z", r)], DATA[(N, dd, u, "X", r)])
            vals.append(r_inf(a, c))
        ys.append(np.mean(vals))
    paper[(N, dd)] = first_cross(x, np.array(ys))
Cq = {}
for cond, (x, qz, qzm, qx) in P.items():
    for name, fn in RATES.items():
        Cq[(cond, name)] = cross_via_q(x, qz, qx, fn)


def run_boot(rep_level):
    allc = {key: [] for key in C0m}
    allx = {key: [] for key in C0x}
    for _ in range(NBOOT):
        cv = curves(boot_sample(rep_level))
        for key, v in crossings(cv, "mean").items():
            allc[key].append(v)
        for key, v in crossings(cv, "max").items():
            allx[key].append(v)
    return ({k: np.array(v) for k, v in allc.items()},
            {k: np.array(v) for k, v in allx.items()})


BR, BRx = run_boot(True)
BS, _ = run_boot(False)


def summ(a):
    ok = ~np.isnan(a)
    if ok.sum() == 0:
        return dict(med=np.nan, lo68=np.nan, hi68=np.nan, lo95=np.nan, hi95=np.nan, sd=np.nan, frac_nan=1.0)
    b = a[ok]
    return dict(med=float(np.median(b)), lo68=float(np.percentile(b, 16)),
                hi68=float(np.percentile(b, 84)), lo95=float(np.percentile(b, 2.5)),
                hi95=float(np.percentile(b, 97.5)), sd=float(np.std(b)),
                frac_nan=float(1 - ok.mean()))


print("\n" + "=" * 96)
print("Zero crossings (us of programmed storage delay). point | boot median [68%] [95%] "
      "| shot-only sd | Q-interp | Qz_max variant")
print("=" * 96)
result = {"points": table_pts, "crossings": {}, "ordering": {}}
for name in RATES:
    print("\n" + name)
    for N, dd in CONDS:
        key = ((N, dd), name)
        s = summ(BR[key]); s2 = summ(BS[key]); sx = summ(BRx[key])
        extra = (" paper-method %.2f" % paper[(N, dd)]) if name == "R_inf" else ""
        print("  N=%d %-4s %5.2f | %5.2f [%5.2f,%5.2f] [%5.2f,%5.2f] nan=%.2f | shot sd %.2f"
              " | Qint %5.2f | Qz_max: %5.2f [%5.2f,%5.2f]%s"
              % (N, "XY4" if dd else "bare", C0m[key], s["med"], s["lo68"], s["hi68"],
                 s["lo95"], s["hi95"], s["frac_nan"], s2["sd"], Cq[key], C0x[key],
                 sx["lo68"], sx["hi68"], extra))
        result["crossings"]["N%d_%s_%s" % (N, "dd" if dd else "bare", name)] = dict(
            point=float(C0m[key]), boot=s, shot_only=s2, q_interp=float(Cq[key]),
            point_Qzmax=float(C0x[key]), boot_Qzmax=sx)

print("\n" + "=" * 96)
print("Ordering test: P_boot[ crossing(N=3) > crossing(N=4) ]  (nan -> treated as > 20 us)")
print("=" * 96)
for name in RATES:
    for dd in (False, True):
        a = np.nan_to_num(BR[((3, dd), name)], nan=99.0)
        b = np.nan_to_num(BR[((4, dd), name)], nan=99.0)
        d = a - b
        p = float(np.mean(a > b))
        print("  %-10s %-4s  P(N3>N4) = %.3f   diff median %+.2f us  95%% [%+.2f, %+.2f]"
              % (name, "XY4" if dd else "bare", p, np.median(d),
                 np.percentile(d, 2.5), np.percentile(d, 97.5)))
        result["ordering"]["%s_%s" % (name, "dd" if dd else "bare")] = dict(
            p_N3_gt_N4=p, diff_med=float(np.median(d)),
            diff_lo95=float(np.percentile(d, 2.5)), diff_hi95=float(np.percentile(d, 97.5)))

print("\nRep-to-rep R_inf at each point (rep0, rep1):")
for N, dd in CONDS:
    s = []
    for u in DELAYS:
        rr = []
        for r in range(REPS):
            a, _, c, _ = q_from(N, DATA[(N, dd, u, "Z", r)], DATA[(N, dd, u, "X", r)])
            rr.append(float(r_inf(a, c)))
        s.append("%g:(%+.3f,%+.3f)" % (u, *rr))
    print("  N=%d %-4s " % (N, "XY4" if dd else "bare"), " ".join(s))

print("\nBootstrap sign of the rate at the first non-zero delay (2 us), rep+shot level:")
result["sign_at_2us"] = {}
for name in RATES:
    for N, dd in CONDS:
        vals = []
        for _ in range(1000):
            s = boot_sample(True)
            a, _, c, _ = q_from(N, s(N, dd, 2, "Z"), s(N, dd, 2, "X"))
            vals.append(float(RATES[name](a, c)))
        vals = np.array(vals)
        print("  %-10s N=%d %-4s  median %+.3f  95%% [%+.3f, %+.3f]  P(rate<0) = %.3f"
              % (name, N, "XY4" if dd else "bare", np.median(vals),
                 np.percentile(vals, 2.5), np.percentile(vals, 97.5), np.mean(vals < 0)))
        result["sign_at_2us"]["N%d_%s_%s" % (N, "dd" if dd else "bare", name)] = dict(
            med=float(np.median(vals)), lo95=float(np.percentile(vals, 2.5)),
            hi95=float(np.percentile(vals, 97.5)), p_neg=float(np.mean(vals < 0)))

with open(os.path.join(paths.OUT_REANA, "C5_windows_out.json"), "w") as f:
    json.dump(result, f, indent=1, default=float)
print("\nwrote C5_windows_out.json")
