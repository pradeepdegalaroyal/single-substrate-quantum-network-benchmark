"""MEM group (X4, X8): headline quantities of C3 (Sec 4) and C7 (Sec 4).

  python -I analyze_MEM.py [--dry | --ideal | files...] [--nboot N]

X4  C3_bell_quadratures.analyse_x4 on all jobs: |rho_00,11|, theta, F_fixed, F_pc per delay and
    arm; tau_bare, tau_xy4 (exp / gauss / stretch), ratio R per job and mean +- sd over jobs.
X8a Ramsey, two quadratures: z(t) = <X> + i<Y>. Envelope |z| fitted with A exp(-(t/T2*)^n)
    (C3 fit_decay 'stretch'); frequency from the periodogram peak of z(t) refined by a linear fit of
    the residual phase; natural detuning = f_fit - f_a (sign: + means the qubit phase advances
    with the artificial rotation).
X8b Hahn echo: P0(t) = a exp(-t/tau) + c (C7_bootstrap.ex), floor free and fixed at 0.5.
Across jobs: mean, between-job sd, and each fit's SE (C7: report both separately).
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import curve_fit
import _alib as A
import C3_bell_quadratures as C3

ex = A.reuse("C7_bootstrap.py", ["ex"])["ex"]


def p0(c):
    return sum(v for k, v in c.items() if k[-1] == "0") / sum(c.values())


def ramsey_fit(t_us, X, Y, sx, sy, fa_hz):
    z = X + 1j * Y
    fgrid = np.linspace(-60, 60, 24001)                         # kHz
    pg = np.abs(np.exp(-2j * np.pi * np.outer(fgrid, t_us) * 1e-3) @ z)
    f0 = fgrid[np.argmax(pg)]
    res = np.unwrap(np.angle(z * np.exp(-2j * np.pi * f0 * t_us * 1e-3)))
    w = np.abs(z) ** 2 + 1e-6
    s, c = np.polyfit(t_us, res, 1, w=np.sqrt(w))
    f = f0 + s / (2 * np.pi) * 1e3
    env = np.abs(z)
    se = np.sqrt((X ** 2 * sx ** 2 + Y ** 2 * sy ** 2) / np.maximum(env ** 2, 1e-6))
    out = {"f_kHz": float(f), "detuning_kHz": float(f - fa_hz / 1e3), "phi0": float(c), "env": env.tolist()}
    try:
        p, pe = C3.fit_decay(t_us, np.clip(env, 0, 1), np.maximum(se, 1e-3), "stretch")
        out.update(A_env=float(p[0]), T2s_us=float(p[1]), T2s_err=float(pe[1]), n=float(p[2]), n_err=float(pe[2]))
    except Exception as e:
        out["env_fit_error"] = repr(e)
    return out


def echo_fit(t, y, shots):
    sg = np.sqrt(np.clip(y * (1 - y), 1e-4, None) / shots)
    o = {}
    try:
        p, cov = curve_fit(ex, t, y, p0=[0.45, 150, 0.55], sigma=sg, absolute_sigma=True,
                           bounds=([0, 1, -0.5], [1.5, 1e5, 1.0]), maxfev=20000)
        o.update(tau_us=float(p[1]), tau_err=float(math.sqrt(cov[1, 1])), floor=float(p[2]))
    except Exception as e:
        o["free_error"] = repr(e)
    try:
        f = lambda x, a, tau: ex(x, a, tau, 0.5)
        p, cov = curve_fit(f, t, y, p0=[0.5, 150], sigma=sg, absolute_sigma=True,
                           bounds=([0, 1], [1.5, 1e5]), maxfev=20000)
        o.update(tau_fixed_us=float(p[1]), tau_fixed_err=float(math.sqrt(cov[1, 1])))
    except Exception as e:
        o["fixed_error"] = repr(e)
    return o


def analyse(jobs, nboot=200):
    recs, out = [], {"jobs": []}
    for n, d in enumerate(jobs):
        R = d["records"]
        for r in R:
            if r["kind"] == "bell_x4":
                recs.append({"arm": r["params"]["arm"], "delay_us": r["params"]["delay_us"],
                             "basis": r["params"]["basis"], "job": n, "counts": r["counts"]["c"]})
        ram = {(r["params"]["quad"], r["params"]["delay_us"]): r for r in R if r["kind"] == "ramsey"}
        ts = sorted({k[1] for k in ram})
        X = np.array([2 * p0(ram[("X", t)]["counts"]["c"]) - 1 for t in ts])
        Y = np.array([2 * p0(ram[("Y", t)]["counts"]["c"]) - 1 for t in ts])
        sh = d["shots"]
        sx = np.sqrt(np.clip(1 - X ** 2, 1e-4, None) / sh); sy = np.sqrt(np.clip(1 - Y ** 2, 1e-4, None) / sh)
        fa = [r for r in R if r["kind"] == "ramsey"][0]["params"]["fa_hz"]
        jr = {"file": d["_file"], "ramsey": ramsey_fit(np.array(ts), X, Y, sx, sy, fa),
              "ramsey_t_us": ts, "ramsey_X": X.tolist(), "ramsey_Y": Y.tolist()}
        ec = sorted([r for r in R if r["kind"] == "echo"], key=lambda r: r["params"]["delay_us"])
        te = np.array([r["params"]["delay_us"] for r in ec]); ye = np.array([p0(r["counts"]["c"]) for r in ec])
        jr["echo"] = echo_fit(te, ye, sh); jr["echo_P0"] = ye.tolist(); jr["echo_t_us"] = te.tolist()
        out["jobs"].append(jr)
    out["x4"] = C3.analyse_x4(recs, nboot=nboot)
    for k in ("T2s_us", "n", "detuning_kHz", "f_kHz"):
        out["ramsey_" + k] = A.mean_sd([j["ramsey"].get(k) for j in out["jobs"]])
    for k in ("tau_us", "floor", "tau_fixed_us"):
        out["echo_" + k] = A.mean_sd([j["echo"].get(k) for j in out["jobs"]])
    return out


def report(o):
    x4 = o["x4"]
    for job, jr in x4["jobs"].items():
        print("X4 job %d" % (job + 1))
        for arm in ("bare", "xy4"):
            print("  %-4s  t(us)  |rho|   theta   F_fixed  F_pc   (p00+p11)/2" % arm)
            for r in jr[arm]["rows"]:
                print("        %6.2f  %.4f  %+.3f  %.4f   %.4f  %.4f" % (r["delay_us"], r["abs_rho"], r["theta"],
                                                                     r["F_fixed"], r["F_pc"], (r["p00"] + r["p11"]) / 2))
            f = jr[arm]["fits"]
            print("        tau exp %s  stretch %s (k %s)  phase slope %.2f kHz" % (
                _g(f["exp"], "tau_us"), _g(f["stretch"], "tau_us"), _g(f["stretch"], "k"), jr[arm]["phase_slope_kHz"]))
        print("  retained ratio |rho|xy4/|rho|bare:", {round(k, 2): round(v, 3) for k, v in jr["retained_ratio"].items()})
    print("X4 summary:", {k: (round(v["mean"], 3) if v["mean"] == v["mean"] else None,
                              None if v.get("sd") is None else round(v["sd"], 3)) for k, v in x4["summary"].items()})
    for i, j in enumerate(o["jobs"]):
        r, e = j["ramsey"], j["echo"]
        print("job %d Ramsey: f %.3f kHz (natural detuning %.3f kHz), T2* %s +- %s us, n %s ; "
              "Echo: tau %s +- %s us (floor %s), floor-0.5 tau %s +- %s us" % (
                  i + 1, r["f_kHz"], r["detuning_kHz"], _g(r, "T2s_us"), _g(r, "T2s_err"), _g(r, "n"),
                  _g(e, "tau_us"), _g(e, "tau_err"), _g(e, "floor"), _g(e, "tau_fixed_us"), _g(e, "tau_fixed_err")))
    print("ACROSS JOBS (mean, between-job sd):")
    for k in ("ramsey_T2s_us", "ramsey_n", "ramsey_detuning_kHz", "echo_tau_us", "echo_floor", "echo_tau_fixed_us"):
        print("  %-22s %.3f  sd %.3f" % (k, *o[k]))


def _g(d, k):
    v = d.get(k)
    return "n/a" if v is None else "%.3g" % v


if __name__ == "__main__":
    nb = 200
    if "--nboot" in sys.argv:
        nb = int(sys.argv[sys.argv.index("--nboot") + 1])
    report(analyse(A.load("MEM", sys.argv[1:]), nboot=nb))
