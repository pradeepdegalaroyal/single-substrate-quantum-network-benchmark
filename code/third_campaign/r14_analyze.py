"""R14 analysis: conference key fraction vs storage delay on ibm_fez, dense 0 to 2.56 us.

Reviewer R1.4 (AQT 6515257, minor revision): measure the n = 4096 zero crossings instead of
interpolating them between the sampled 0 and 2 us points.

Formulas are the ones of the R2 Table 6 pipeline (reanalysis/C5_windows_final.py, verified to
reproduce C5_windows_final_out.json exactly on the first-campaign data, see r14_verify_c5.py):
  Q_AB,i = disagreement of recipient i with Alice (circuit qubit 0) in the Z basis
  Q_X    = (1 - <X^{(x)N}>) / 2
  key fraction = (1 - h(Q_X + 2 xi_X) - f h(max_i Q_ABi)) for the asymptotic case,
  and C4_finite_key.ell_G18_practical for finite blocks n = 4096, 1e4, 1e6 (f = 1.16).
The epsilon split is pinned to the first-campaign values, computed from the first-campaign
delay-0 bare N = 3 data exactly as in C5 (stated in the paper: 4.35e-11, 1.29e-11 at n = 4096).

Primary zero crossing: first sign change of the sampled key fraction (C5 rule, linear
interpolation), bootstrap over copies (4 copies: 2 runs x 2 copies) and shots, 2000 resamples.
Secondary checks: per-run crossings, and an ordinary least-squares crossing over all points.

Run:  python -I r14_analyze.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths
import json, math, os, sys
import numpy as np

ROOT = paths.ARCHIVE
REANA = os.path.join(paths.CODE, "reanalysis")
sys.path.insert(0, REANA)
import C4_finite_key as C4  # noqa: E402

B1 = os.path.join(paths.FIRST, "batchB_t5_dense.json")
C5REF = os.path.join(REANA, "C5_windows_final_out.json")
NEW = paths.THIRD
EPS_TOT, EPS_EC, F = 1e-10, 1e-15, 1.16
SIZES = (float("inf"), 4096, 10_000, 1_000_000)
SLAB = {float("inf"): "ninf", 4096: "n4096", 10_000: "n10000", 1_000_000: "n1000000"}
NBOOT = 2000
RNG = np.random.default_rng(14)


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


# ---- bit tables: Alice = circuit qubit 0 = last character of the Qiskit bitstring (as in C5)
TAB = {}
for N in (3, 4):
    outs = [format(i, "0%db" % N) for i in range(2 ** N)]
    dis = np.array([[1.0 if b[-1 - j] != b[-1] else 0.0 for j in range(1, N)] for b in outs])
    par = np.array([(-1) ** (b.count("1") % 2) for b in outs], float)
    TAB[N] = (outs, dis, par)


def qs(N, vz, vx):
    _, dis, par = TAB[N]
    return (vz / vz.sum()) @ dis, (1 - (vx / vx.sum()) @ par) / 2


def load_first():
    """First campaign (batchB). Copies = the two repetitions in the single run."""
    B = json.load(open(B1))
    data, copies = {}, sorted({r["rep"] for r in B["records"]})
    for r in B["records"]:
        N = r["N"]; outs = TAB[N][0]
        v = np.zeros(2 ** N)
        for k_, c in r["counts"].items():
            v[outs.index(k_.replace(" ", "")[-N:])] += c
        data[(N, bool(r["dd"]), float(r["delay_us"]), r["basis"], r["rep"])] = v
    return data, copies, [float(u) for u in B["delays_us"]], B["Ns"]


def load_new():
    """R14 runs: job 1 -> copies 0, 1; job 2 -> copies 2, 3 (two copies of 2048 shots each)."""
    data, delays, Ns = {}, set(), set()
    for j in (1, 2):
        d = json.load(open(os.path.join(NEW, "counts_job%d.json" % j)))
        for r in d["records"]:
            N = r["N"]; outs = TAB[N][0]
            v = np.zeros(2 ** N)
            for k_, c in r["counts"].items():
                v[outs.index(k_.replace(" ", "")[-N:])] += c
            cid = 2 * (j - 1) + r["rep"]
            data[(N, bool(r["dd"]), float(r["delay_us"]), r["basis"], cid)] = v
            delays.add(float(r["delay_us"])); Ns.add(N)
    return data, [0, 1, 2, 3], sorted(delays), sorted(Ns)


# ---- fixed epsilon split, from the first-campaign delay-0 bare N = 3 data (as in C5)
D1, COP1, DEL1, NS1 = load_first()
qab0, qx0 = qs(3, sum(D1[(3, False, 0.0, "Z", c)] for c in COP1),
               sum(D1[(3, False, 0.0, "X", c)] for c in COP1))
SPLIT = {}
for n in SIZES[1:]:
    _, info = C4.ell_G18_practical(3, n, n, qx0, list(qab0), EPS_TOT, EPS_EC, F)
    SPLIT[n] = info


def key_fraction(N, n, qab, qx):
    if math.isinf(n):
        return float(1 - hv(qx) - hv(np.max(qab)))
    i = SPLIT[n]
    v = n * (1 - hv(qx + i["dX"])) - F * n * hv(np.max(qab)) \
        - math.log2(2 * (N - 1) / EPS_EC) - 2 * math.log2(1 / (2 * i["eps_PA"]))
    return float(v) / n


def first_cross(x, y):
    """C5 rule: 0 if the first point is not positive; else linear interpolation at the first
    sign change from positive to non-positive; NaN if the key fraction stays positive."""
    if y[0] <= 0:
        return 0.0
    for i in range(len(x) - 1):
        if y[i] > 0 >= y[i + 1]:
            return x[i] + y[i] / (y[i] - y[i + 1]) * (x[i + 1] - x[i])
    return float("nan")


CONDS = [(N, dd) for N in (3, 4) for dd in (False, True)]


def sample_point(DATA, copies, N, dd, u, b):
    return sum(DATA[(N, dd, u, b, c)] for c in copies)


def sample_boot(DATA, copies, N, dd, u, b):
    tot = 0
    for c in RNG.choice(copies, len(copies)):
        v = DATA[(N, dd, u, b, c)]
        tot = tot + RNG.multinomial(int(v.sum()), v / v.sum())
    return tot


def sample_boot_hier(DATA, copies, N, dd, u, b):
    """Hierarchical bootstrap: runs (groups of copies) with replacement, then copies within each
    chosen run with replacement, then shots (multinomial) within each chosen copy."""
    groups = sorted({c // 2 for c in copies})
    tot = 0
    for g in RNG.choice(groups, len(groups)):
        members = [c for c in copies if c // 2 == g]
        for c in RNG.choice(members, len(members)):
            v = DATA[(N, dd, u, b, c)]
            tot = tot + RNG.multinomial(int(v.sum()), v / v.sum())
    return tot


def curves(DATA, copies, delays, sampler):
    """Key fraction per condition, size, and delay. Returns {(N,dd,n): (crossing, y_list)}."""
    out = {}
    for N, dd in CONDS:
        x = [prog_us(u, dd) for u in delays]
        q = [qs(N, sampler(DATA, copies, N, dd, u, "Z"), sampler(DATA, copies, N, dd, u, "X"))
             for u in delays]
        for n in SIZES:
            y = [key_fraction(N, n, a, c) for a, c in q]
            out[(N, dd, n)] = (first_cross(x, y), y, q)
    return out


def ols_cross(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    if b >= 0:
        return float("nan")
    return float(-a / b)


def run_analysis(DATA, copies, delays, label, nboot=NBOOT):
    P = curves(DATA, copies, delays, sample_point)
    x_grid = {dd: [prog_us(u, dd) for u in delays] for dd in (False, True)}
    BS = {k: [] for k in P}
    for _ in range(nboot):
        cur = curves(DATA, copies, delays, sample_boot_hier)
        for k, (c, _, _) in cur.items():
            BS[k].append(c)
    res = {}
    for N, dd in CONDS:
        for n in SIZES:
            c_pt, y, q = P[(N, dd, n)]
            a = np.array(BS[(N, dd, n)], float)
            ok = ~np.isnan(a)
            a = np.where(ok, a, np.inf)          # no sign change on the grid -> beyond the last delay
            lo, med, hi = np.percentile(a, [2.5, 50, 97.5], method="nearest")
            res[(N, dd, n)] = dict(point=c_pt, med=float(med), lo=float(lo), hi=float(hi),
                                   nan_frac=float(1 - ok.mean()), rates=y)
    # per-point rates: Q_AB (vs Alice) and Q_X, at each delay
    rates_table = {}
    for N, dd in CONDS:
        rates_table[(N, dd)] = [
            (u, [float(v) for v in qs(N, sample_point(DATA, copies, N, dd, u, "Z"),
                                      sample_point(DATA, copies, N, dd, u, "X"))[0]],
             float(qs(N, sample_point(DATA, copies, N, dd, u, "Z"),
                      sample_point(DATA, copies, N, dd, u, "X"))[1]))
            for u in delays]
    return dict(label=label, res=res, rates=rates_table, delays=delays, x_grid=x_grid)


def fmt(v):
    return "-" if (v is None or (isinstance(v, float) and math.isnan(v))) else "%.3f" % v


def fmt_cross(v):
    if v is None or math.isnan(v) or math.isinf(v):
        return "> %.3f" % DEL2[-1]
    return "%.3f" % v


def endpoint_cross(N, dd, n, RES):
    """Interpolation between the 0 and the 2.048 us points only (what R2 did with its 0 and 2 us points)."""
    ia, ib = DEL2.index(0.0), DEL2.index(2.048)
    y = RES[(N, dd, n)]["rates"]
    return first_cross([prog_us(0.0, dd), prog_us(2.048, dd)], [y[ia], y[ib]])


def main():
    global DEL2
    print("SPLIT pinned to first campaign:", {n: {k: float("%.3g" % v) for k, v in SPLIT[n].items()}
                                             for n in SIZES[1:]})
    FIRST = run_analysis(D1, COP1, DEL1, "first campaign", nboot=200)
    D2, COP2, DEL2_, NS2 = load_new()
    DEL2 = DEL2_
    NEWR = run_analysis(D2, COP2, DEL2_, "R14 both runs (4 copies)")
    RUN = {}
    for jlabel, cps in (("run1", [0, 1]), ("run2", [2, 3])):
        RUN[jlabel] = run_analysis(D2, cps, DEL2_, "R14 " + jlabel, nboot=500)

    L = []
    L.append("| Condition | delay (us) | Q_AB,1 / Q_AB,2 / Q_AB,3 | max Q_AB | Q_X | key frac asymptotic | key frac n=4096 | key frac n=10^4 | key frac n=10^6 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for N, dd in CONDS:
        for i, u in enumerate(NEWR["delays"]):
            _, qab, qx = NEWR["rates"][(N, dd)][i]
            ys = [NEWR["res"][(N, dd, n)]["rates"][i] for n in SIZES]
            L.append("| N=%d %s | %.3f | %s | %.4f | %.4f | %s | %s | %s | %s |" % (
                N, "XY4" if dd else "bare", u, " / ".join("%.4f" % v for v in qab), max(qab), qx,
                fmt(ys[0]), fmt(ys[1]), fmt(ys[2]), fmt(ys[3])))
    out_tables = L

    cross = ["| Storage | N | Asymptotic | n=4096 (collected) | n=10^4 | n=10^6 | n=4096, endpoints only (0 and 2.048 us) |",
             "|---|---|---|---|---|---|---|"]
    def cell(d):
        if d["point"] == 0.0 and d["rates"][0] <= 0:
            return "closed at 0 us (no positive key at 0 us)"
        if math.isnan(d["point"]) or math.isinf(d["hi"]) and math.isinf(d["lo"]):
            return "> %.3f (not resolved)" % DEL2[-1]
        return "%s (median %s, 95%% [%s, %s])" % (fmt_cross(d["point"]), fmt_cross(d["med"]),
                                                  fmt_cross(d["lo"]), fmt_cross(d["hi"]))
    for dd in (False, True):
        for N in (3, 4):
            r = NEWR["res"]
            ep = endpoint_cross(N, dd, 4096, NEWR["res"])
            cross.append("| %s | %d | %s | %s | %s | %s | %s |" % (
                "XY4" if dd else "Bare", N, cell(r[(N, dd, float("inf"))]), cell(r[(N, dd, 4096)]),
                cell(r[(N, dd, 10_000)]), cell(r[(N, dd, 1_000_000)]), fmt_cross(ep)))

    cmp_lines = ["| Condition | R14 delay used | first campaign delay used | first campaign key frac n=4096 | R14 key frac n=4096 (both runs) | run 1 | run 2 |",
                 "|---|---|---|---|---|---|---|"]
    for N, dd in CONDS:
        for u_req in (0.0, 2.048):
            i1 = min(range(len(DEL1)), key=lambda k: abs(DEL1[k] - (u_req if u_req > 0 else 0.0) if u_req > 0 else DEL1[k]))
            i1 = DEL1.index(0.0) if u_req == 0.0 else DEL1.index(2.0)
            i2 = DEL2_.index(0.0) if u_req == 0.0 else DEL2_.index(2.048)
            f1 = FIRST["res"][(N, dd, 4096)]["rates"][i1]
            f2 = NEWR["res"][(N, dd, 4096)]["rates"][i2]
            r1 = RUN["run1"]["res"][(N, dd, 4096)]["rates"][i2]
            r2 = RUN["run2"]["res"][(N, dd, 4096)]["rates"][i2]
            cmp_lines.append("| N=%d %s | %.3f | %.3f (nominal) | %s | %s | %s | %s |" % (
                N, "XY4" if dd else "bare", DEL2_[i2], DEL1[i1], fmt(f1), fmt(f2), fmt(r1), fmt(r2)))

    run_lines = ["| Condition | run 1 crossing, n=4096 (point; median [95%]) | run 2 crossing, n=4096 (point; median [95%]) | pooled, n=4096 (point; median [95%]) |",
                 "|---|---|---|---|"]
    def rc(d):
        return "%s (%s [%s, %s])" % (fmt_cross(d["point"]), fmt_cross(d["med"]), fmt_cross(d["lo"]), fmt_cross(d["hi"]))
    for N, dd in CONDS:
        run_lines.append("| N=%d %s | %s | %s | %s |" % (
            N, "XY4" if dd else "bare", rc(RUN["run1"]["res"][(N, dd, 4096)]),
            rc(RUN["run2"]["res"][(N, dd, 4096)]), rc(NEWR["res"][(N, dd, 4096)])))

    text = "\n".join(["## Key fraction vs delay (both runs, 4 copies)", ""] + out_tables + ["",
                     "## Zero crossings (both runs; bootstrap over runs, copies and shots, 2000 resamples)", ""] +
                     cross + ["",
                     "## Comparison with the first campaign (same formula, same epsilon split; nominal delays)", ""] +
                     cmp_lines + ["",
                     "## Run-to-run (each run alone, 500 resamples; pooled column from both runs)", ""] +
                     run_lines) + "\n"
    open(os.path.join(paths.out("third_campaign"), "tables_R14_generated.md"), "w", encoding="utf-8").write(text)
    print(text)

    res_json = {}
    for N, dd in CONDS:
        for n in SIZES:
            k = "N%d_%s_%s" % (N, "xy4" if dd else "bare", SLAB[n])
            d = NEWR["res"][(N, dd, n)]
            res_json[k] = {"point": d["point"], "boot_median": d["med"], "lo95": d["lo"], "hi95": d["hi"],
                           "nan_frac": d["nan_frac"], "rates": d["rates"], "delays_us": DEL2_,
                           "run1": RUN["run1"]["res"][(N, dd, n)], "run2": RUN["run2"]["res"][(N, dd, n)]}
    json.dump(res_json, open(os.path.join(paths.out("third_campaign"), "results_R14.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("wrote", os.path.join(paths.out("third_campaign"), "results_R14.json"))


if __name__ == "__main__":
    main()
