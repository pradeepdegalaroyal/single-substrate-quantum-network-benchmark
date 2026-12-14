"""C3 (b, c): phase-corrected Bell fidelity from both coherence quadratures.

Two modes
  python -I C3_bell_quadratures.py existing   # what Batch A (ZZ, XX, YY only) can and cannot give
  python -I C3_bell_quadratures.py simtest    # test the X4 analysis on simulated counts

Identities used (rho in the computational basis |q1 q0>, symmetric in the pair)
  <ZZ>        = p00 + p11 - p01 - p10            ->  p00 + p11 = (1 + <ZZ>)/2
  <XX> - <YY> = 4 Re rho_{00,11}
  <XY> + <YX> = -4 Im rho_{00,11}
  <XX> + <YY> = 4 Re rho_{01,10}
  F_fixed  = <Phi+|rho|Phi+> = (1 + <XX> - <YY> + <ZZ>)/4          (Eq. swapfid)
  F_pc     = max_phi <Phi_phi|rho|Phi_phi> = (p00+p11)/2 + |rho_{00,11}|
           = (1 + <ZZ>)/4 + (1/4) sqrt((<XX>-<YY>)^2 + (<XY>+<YX>)^2)
  with |Phi_phi> = (|00> + e^{i phi}|11>)/sqrt2, local-unitarily equivalent to Phi+.

Only the sums XX-YY and XY+YX enter, so the result does not depend on which
qubit carries X and which carries Y in the XY/YX settings.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW_A = os.path.join(paths.FIRST,
                     "batchA_coherence.json")
SETTINGS = ("ZZ", "XX", "YY", "XY", "YX")


# ----------------------------------------------------------------- basics
def corr(counts):
    tot = sum(counts.values())
    return sum(v * (-1) ** (k.replace(" ", "").count("1") % 2) for k, v in counts.items()) / tot


def p_even(counts):
    tot = sum(counts.values())
    p00 = sum(v for k, v in counts.items() if k.replace(" ", "") == "00") / tot
    p11 = sum(v for k, v in counts.items() if k.replace(" ", "") == "11") / tot
    return p00, p11


def point_estimates(cset):
    """cset: dict setting -> counts for one (arm, delay, job)."""
    zz, xx, yy = corr(cset["ZZ"]), corr(cset["XX"]), corr(cset["YY"])
    p00, p11 = p_even(cset["ZZ"])
    re = (xx - yy) / 4.0
    out = {"ZZ": zz, "XX": xx, "YY": yy, "p00": p00, "p11": p11,
           "Re_rho": re, "Re_rho_odd": (xx + yy) / 4.0,
           "F_fixed": 0.25 * (1 + xx - yy + zz)}
    if "XY" in cset and "YX" in cset:
        xy, yx = corr(cset["XY"]), corr(cset["YX"])
        im = -(xy + yx) / 4.0
        out.update({"XY": xy, "YX": yx, "Im_rho": im, "abs_rho": float(np.hypot(re, im)),
                    "theta": float(np.arctan2(im, re)),
                    "F_pc": 0.25 * (1 + zz) + float(np.hypot(re, im))})
    else:  # bracket from positivity: |Re| <= |rho| <= sqrt(p00 p11)
        out.update({"F_pc_lower": 0.25 * (1 + zz) + abs(re),
                    "F_pc_upper": 0.25 * (1 + zz) + float(np.sqrt(p00 * p11))})
    return out


def fit_decay(t, y, sig=None, model="exp"):
    """|rho|(t) = A exp(-(t/tau)^k); k = 1 (exp), 2 (gauss) or free in [0.5, 3] (stretch).

    Returns (A, tau[, k]) and their standard errors."""
    if model == "stretch":
        f = lambda x, A, tau, k: A * np.exp(-(x / tau) ** k)
        p, cov = curve_fit(f, t, y, p0=[max(y[0], 0.1), max(t) / 2 + 1, 1.5], sigma=sig,
                           absolute_sigma=sig is not None,
                           bounds=([0, 0.1, 0.5], [1.0, 1e5, 3.0]), maxfev=20000)
        return p, np.sqrt(np.diag(cov))
    k = 1.0 if model == "exp" else 2.0
    f = lambda x, A, tau: A * np.exp(-(x / tau) ** k)
    p, cov = curve_fit(f, t, y, p0=[max(y[0], 0.1), max(t) / 2 + 1], sigma=sig,
                       absolute_sigma=sig is not None, bounds=([0, 0.1], [1.0, 1e5]),
                       maxfev=20000)
    return p, np.sqrt(np.diag(cov))


def model_eval(t, p, model):
    k = {"exp": 1.0, "gauss": 2.0}.get(model, p[2] if len(p) > 2 else 1.0)
    return p[0] * np.exp(-(t / p[1]) ** k)


def unwrap_slope(t, theta):
    """Linear fit to unwrapped phase -> summed detuning (kHz) if sampling allows it."""
    th = np.unwrap(theta)
    s, c = np.polyfit(t, th, 1)
    return s / (2 * np.pi) * 1e3, th  # rad/us -> kHz


# ----------------------------------------------------------------- X4 analysis
def analyse_x4(records, nboot=200, seed=1):
    """records: list of {arm: 'bare'|'xy4', delay_us, basis in SETTINGS, job, counts}.

    The t = 0 XY4 point may be omitted; the bare t = 0 point is then used for both arms.
    Returns per-job tables, per-job fits, and the cross-job summary.
    """
    rng = np.random.default_rng(seed)
    idx = {}
    for r in records:
        idx.setdefault((r["arm"], r["job"], r["delay_us"]), {})[r["basis"]] = r["counts"]
    jobs = sorted({k[1] for k in idx})
    delays = sorted({k[2] for k in idx})
    res = {"jobs": {}, "summary": {}}
    for job in jobs:
        jr = {}
        for arm in ("bare", "xy4"):
            rows = []
            for t in delays:
                cs = idx.get((arm, job, t)) or (idx.get(("bare", job, t)) if t == 0 else None)
                if cs is None or any(s not in cs for s in SETTINGS):
                    continue
                pe = point_estimates(cs)
                # parametric bootstrap of |rho| and F_pc from the counts
                bs = []
                for _ in range(nboot):
                    cb = {}
                    for s in SETTINGS:
                        keys = list(cs[s].keys())
                        n = sum(cs[s].values())
                        pv = np.array([cs[s][k] for k in keys], float) / n
                        cb[s] = dict(zip(keys, rng.multinomial(n, pv)))
                    b = point_estimates(cb)
                    bs.append((b["abs_rho"], b["F_pc"]))
                bs = np.array(bs)
                pe["abs_rho_se"] = float(bs[:, 0].std(ddof=1))
                pe["F_pc_se"] = float(bs[:, 1].std(ddof=1))
                pe["delay_us"] = t
                rows.append(pe)
            t_arr = np.array([r["delay_us"] for r in rows], float)
            y = np.array([r["abs_rho"] for r in rows])
            e = np.array([max(r["abs_rho_se"], 1e-3) for r in rows])
            fits = {}
            for model in ("exp", "gauss", "stretch"):
                try:
                    p, pe_ = fit_decay(t_arr, y, e, model)
                    chi2 = float(np.sum(((y - model_eval(t_arr, p, model)) / e) ** 2))
                    fits[model] = {"A": float(p[0]), "tau_us": float(p[1]),
                                   "tau_err_us": float(pe_[1]),
                                   "k": float(p[2]) if model == "stretch" else (1.0 if model == "exp" else 2.0),
                                   "chi2_red": chi2 / max(len(y) - len(p), 1)}
                except Exception as ex:  # keep going, record failure
                    fits[model] = {"error": repr(ex)}
            det_khz, th_unw = unwrap_slope(t_arr, np.array([r["theta"] for r in rows]))
            jr[arm] = {"rows": rows, "fits": fits, "phase_slope_kHz": float(det_khz)}
        # model-free: ratio of retained coherence |rho_xy4|/|rho_bare| at each common delay
        rb = {r["delay_us"]: r["abs_rho"] for r in jr["bare"]["rows"]}
        jr["retained_ratio"] = {t: r["abs_rho"] / rb[t] for r in jr["xy4"]["rows"]
                                for t in [r["delay_us"]] if t in rb and rb[t] > 0}
        for model in ("exp", "gauss", "stretch"):
            try:
                jr["ratio_" + model] = jr["xy4"]["fits"][model]["tau_us"] / jr["bare"]["fits"][model]["tau_us"]
            except Exception:
                jr["ratio_" + model] = None
        res["jobs"][job] = jr
    for key in ("ratio_exp", "ratio_gauss", "ratio_stretch"):
        v = np.array([res["jobs"][j][key] for j in jobs if res["jobs"][j][key] is not None])
        res["summary"][key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                               "per_job": v.tolist()}
    for arm in ("bare", "xy4"):
        for model in ("exp", "gauss", "stretch"):
            v = np.array([res["jobs"][j][arm]["fits"][model].get("tau_us", np.nan) for j in jobs])
            res["summary"]["tau_%s_%s" % (arm, model)] = {
                "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else None}
    return res


# ----------------------------------------------------------------- simulation
I2 = np.eye(2)
PX = np.array([[0, 1], [1, 0]], complex)
H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
SDG = np.diag([1, -1j])
ROT = {"Z": I2, "X": H, "Y": H @ SDG}  # basis change applied before Z readout


def kron(a, b):
    return np.kron(a, b)


def channel_1q(rho, q, t, T1, coh, delta_khz):
    """Amplitude damping, extra pure dephasing (factor coh), Z rotation, on qubit q (0 = right)."""
    g = 1 - np.exp(-t / T1)
    K = [np.array([[1, 0], [0, np.sqrt(1 - g)]]), np.array([[0, np.sqrt(g)], [0, 0]])]
    lam = 1 - coh  # phase-flip mixing so that off-diagonal *= coh
    P = [np.sqrt(1 - lam / 2) * I2, np.sqrt(lam / 2) * np.diag([1, -1])]
    U = np.diag([np.exp(-1j * np.pi * delta_khz * 1e-3 * t), np.exp(1j * np.pi * delta_khz * 1e-3 * t)])
    for ops in (K, P, [U]):
        new = np.zeros_like(rho)
        for k in ops:
            full = kron(I2, k) if q == 0 else kron(k, I2)
            new += full @ rho @ full.conj().T
        rho = new
    return rho


def sim_state(t, arm, P):
    psi = np.zeros(4, complex); psi[0] = psi[3] = 1 / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    for q in (0, 1):
        if arm == "bare":
            coh = np.exp(-(t / P["Tphi_bare"][q]) ** 2)       # quasi-static noise: Gaussian
            det = P["delta_khz"][q]
        else:
            coh = np.exp(-t / P["Tphi_xy4"][q])               # residual: exponential
            det = P["delta_xy4_khz"][q]
        rho = channel_1q(rho, q, t, P["T1"][q], coh, det)
    return rho


def probs(rho, setting):
    U = kron(ROT[setting[0]], ROT[setting[1]])   # setting[0] on qubit 1, [1] on qubit 0
    r = U @ rho @ U.conj().T
    p = np.clip(np.real(np.diag(r)), 0, None)
    return dict(zip(("00", "01", "10", "11"), p / p.sum()))


def simulate(delays, P, shots, jobs, rng, ro=0.0):
    recs = []
    for job in range(jobs):
        for arm in ("bare", "xy4"):
            for t in delays:
                if arm == "xy4" and t == 0:
                    continue
                rho = sim_state(t, arm, P)
                for s in SETTINGS:
                    pr = probs(rho, s)
                    keys = list(pr)
                    pv = np.array([pr[k] for k in keys])
                    if ro:  # symmetric independent readout flips
                        M1 = np.array([[1 - ro, ro], [ro, 1 - ro]])
                        pv = kron(M1, M1) @ pv
                    c = rng.multinomial(shots, pv / pv.sum())
                    recs.append({"arm": arm, "job": job, "delay_us": t, "basis": s,
                                 "counts": {k: int(v) for k, v in zip(keys, c) if v}})
    return recs


def simtest():
    rng = np.random.default_rng(7)
    delays = [k * 0.256 for k in (0, 31, 63, 110, 172, 234)]   # 0, 7.9, 16.1, 28.2, 44.0, 59.9 us; multiples of 256 ns
    P = {"T1": (167.0, 125.0), "Tphi_bare": (45.0, 60.0), "Tphi_xy4": (300.0, 300.0),
         "delta_khz": (8.6, 16.0), "delta_xy4_khz": (0.0, 0.0)}
    # ground truth for |rho_{00,11}|(t): 0.5 * sqrt((1-g1)(1-g2)) * coh1 * coh2
    truth = {}
    for arm in ("bare", "xy4"):
        truth[arm] = [abs(sim_state(t, arm, P)[0, 3]) for t in delays]
    recs = simulate(delays, P, shots=2048, jobs=3, rng=rng)
    res = analyse_x4(recs, nboot=100)
    print("SIMULATED X4 (3 jobs, 2048 shots, 6 delays, 5 settings)")
    print("truth: summed detuning %.1f kHz (bare), 0 (xy4)" % sum(P["delta_khz"]))
    j0 = res["jobs"][0]
    print(" t(us)  arm   F_fixed  F_pc   |rho| (se)     truth |rho|  theta(deg)")
    for arm in ("bare", "xy4"):
        for r, tr in zip(j0[arm]["rows"], truth[arm]):
            print(" %6.2f %-4s  %.3f   %.3f  %.4f (%.4f)  %.4f      %7.1f"
                  % (r["delay_us"], arm, r["F_fixed"], r["F_pc"], r["abs_rho"], r["abs_rho_se"],
                     tr, np.degrees(r["theta"])))
    for arm in ("bare", "xy4"):
        for m in ("exp", "gauss", "stretch"):
            f = j0[arm]["fits"][m]
            print("job0 %-4s %-7s tau = %.1f +/- %.1f us  k = %.2f  chi2_red %.2f" %
                  (arm, m, f["tau_us"], f["tau_err_us"], f["k"], f["chi2_red"]))
        print("job0 %-4s phase slope %.1f kHz" % (arm, j0[arm]["phase_slope_kHz"]))
    for key, v in res["summary"].items():
        print("summary %-18s mean %.3f  sd %s" % (key, v["mean"], "%.3f" % v["sd"] if v.get("sd") is not None else "-"))
    # truth for the stretched model: per-arm tau from noiseless |rho|
    tt = np.array(delays)
    for arm in ("bare", "xy4"):
        p, _ = fit_decay(tt, np.array(truth[arm]), None, "stretch")
        print("noiseless %-4s stretch fit: tau %.1f us, k %.2f" % (arm, p[1], p[2]))
    # checks
    err = max(abs(r["abs_rho"] - tr) for arm in ("bare", "xy4")
              for r, tr in zip(j0[arm]["rows"], truth[arm]))
    print("max |rho| error vs truth (job 0): %.4f" % err)
    # exact (infinite-shot) check of the identities
    for t in (0, 13.0, 31.0):
        rho = sim_state(t, "bare", P)
        ex = {s: sum(v * (-1) ** (k.count("1") % 2) for k, v in probs(rho, s).items()) for s in SETTINGS}
        re, im = (ex["XX"] - ex["YY"]) / 4, -(ex["XY"] + ex["YX"]) / 4
        assert abs(re - rho[0, 3].real) < 1e-12 and abs(im - rho[0, 3].imag) < 1e-12
        F = np.real(np.array([1, 0, 0, 1]) @ rho @ np.array([1, 0, 0, 1])) / 2
        assert abs(F - 0.25 * (1 + ex["XX"] - ex["YY"] + ex["ZZ"])) < 1e-12
    print("identity checks (Re/Im rho_{00,11}, Eq. swapfid): PASS")
    json.dump(res, open(os.path.join(paths.OUT_REANA, "C3_bell_quadratures_simtest_out.json"), "w"),
              indent=1, default=float)


# ----------------------------------------------------------------- existing data
def existing():
    d = json.load(open(RAW_A))
    recs = [r for r in d["records"] if r["kind"] == "bell"]
    print("Batch A job", d["job_id"], " qubits", d["bell_qubits"], " shots", d["shots"])
    print("Settings measured:", sorted({r["basis"] for r in recs}), "(no XY, YX)")
    out = []
    print(" arm  t(us) rep  ZZ      XX      YY     Re_rho  Re_odd  F_fixed  F_pc_lo  F_pc_hi")
    for dd in (False, True):
        for t in d["delays_us"]:
            for rep in range(d["reps"]):
                cs = {r["basis"]: r["counts"] for r in recs
                      if r["dd"] == dd and r["delay_us"] == t and r["rep"] == rep}
                pe = point_estimates(cs)
                pe.update({"arm": "xy4" if dd else "bare", "delay_us": t, "rep": rep})
                out.append(pe)
                print(" %-4s %4d  %d  %+.3f  %+.3f  %+.3f  %+.3f  %+.3f   %.3f    %.3f    %.3f"
                      % (pe["arm"], t, rep, pe["ZZ"], pe["XX"], pe["YY"], pe["Re_rho"],
                         pe["Re_rho_odd"], pe["F_fixed"], pe["F_pc_lower"], pe["F_pc_upper"]))
    print("\nRep-mean table")
    print(" arm  t(us)  F_fixed  F_pc in [lo, hi]    (p00+p11)/2")
    for arm in ("bare", "xy4"):
        for t in d["delays_us"]:
            g = [r for r in out if r["arm"] == arm and r["delay_us"] == t]
            m = lambda k: float(np.mean([r[k] for r in g]))
            print(" %-4s %4d   %.3f    [%.3f, %.3f]      %.3f"
                  % (arm, t, m("F_fixed"), m("F_pc_lower"), m("F_pc_upper"),
                     0.25 * (1 + m("ZZ"))))
    # model-dependent sensitivity only: Re rho(t) = A exp(-(t/tau)^k) cos(2 pi D t + p0), bare arm
    print("\nMODEL-DEPENDENT scan (bare): Re rho_{00,11}(t) = A exp(-(t/tau)^k) cos(2 pi D t + p0)")
    t = np.array(d["delays_us"], float)
    y = np.array([np.mean([r["Re_rho"] for r in out if r["arm"] == "bare" and r["delay_us"] == tt]) for tt in t])
    e = np.full_like(y, 0.01)
    scan = []
    for k in (1.0, 2.0):
        f = lambda x, A, tau, D, p0: A * np.exp(-(x / tau) ** k) * np.cos(2 * np.pi * D * 1e-3 * x + p0)
        best = []
        for D0 in np.arange(1.0, 60.0, 1.0):
            for sgn in (1, -1):
                try:
                    p, _ = curve_fit(f, t, y, p0=[0.48, 60.0, D0, 0.0], sigma=e, maxfev=20000,
                                     bounds=([0.3, 1.0, 0.0, -np.pi], [0.5, 2000.0, 80.0, np.pi]))
                except Exception:
                    continue
                chi = float(np.sum(((y - f(t, *p)) / e) ** 2))
                best.append((round(chi, 2), round(p[1], 1), round(p[2], 2), round(p[3], 2)))
        best = sorted(set(best))[:6]
        print(" k=%d  lowest chi2 solutions (chi2, tau_us, D_kHz, phase0):" % k)
        for b in best:
            print("     ", b)
        scan.append({"k": k, "best": best})
    json.dump({"points": out, "model_scan_bare": scan},
              open(os.path.join(paths.OUT_REANA, "C3_bell_existing_out.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "existing"
    {"existing": existing, "simtest": simtest}[mode]()
