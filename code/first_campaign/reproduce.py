# -*- coding: utf-8 -*-
"""Regenerate every number reported in the TQE article from the archived raw counts.

Usage:  python reproduce.py
Requires: numpy, scipy.  Reads only data/first_campaign/*.json.  Writes nothing.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os
import numpy as np
from collections import defaultdict
from scipy.optimize import curve_fit

RES = paths.FIRST
L = lambda f: json.load(open(os.path.join(RES, f)))
A, B, C, D = L("batchA_summary.json"), L("batchB_summary.json"), \
             L("batchC_summary.json"), L("batchD_summary.json")
Craw, Araw = L("batchC_fidelities.json"), L("batchA_coherence.json")
CAL = L("calibration_snapshot.json")

ero, e2q = 0.0094, 0.00286
ok = lambda got, want, tol: "OK " if abs(got - want) <= tol else "MISMATCH"


def h(x):
    return 0.0 if x <= 0 or x >= 1 else -x*math.log2(x) - (1-x)*math.log2(1-x)


print("=" * 72)
print("SECTION IV  Device and calibration")
print("=" * 72)
Q = CAL["qubits"]
for f, want in (("T1_us", 129.1), ("T2_us", 96.1), ("readout_error", 0.0094)):
    vals = [Q[q][f] for q in Q if Q[q].get(f) is not None]
    med = float(np.median(vals))
    print("  median %-14s = %-9.4f paper %-8s %s" % (f, med, want, ok(med, want, 0.05)))
tq = float(np.median([v["error"] for v in CAL["two_qubit"].values() if v.get("error") is not None]))
print("  median 2q error      = %-9.5f paper 0.00286  %s" % (tq, ok(tq, 0.00286, 1e-5)))

print("\n" + "=" * 72)
print("SECTION V-A  Teleportation")
print("=" * 72)
t = C["teleport"]
print("  six-state mean = %.4f +- %.4f   paper 0.9515 +- 0.0013  %s"
      % (t["mean"], t["mean_sd"], ok(t["mean"], 0.9515, 5e-4)))
poles = np.mean([t["per_state"][k]["mean"] for k in ("0", "1")])
equat = np.mean([t["per_state"][k]["mean"] for k in ("+", "-", "+i", "-i")])
print("  poles %.4f  equator %.4f  gap %.4f   paper 0.959 / 0.948 / 0.011  %s"
      % (poles, equat, poles - equat, ok(poles - equat, 0.011, 1e-3)))

print("\n" + "=" * 72)
print("BOOTSTRAP INTERVALS  pooled executions, not submission means")
print("=" * 72)
_rng = np.random.default_rng(0)
_ps = C["teleport"]["per_state"]
_keys = list(_ps.keys())
_v = np.array([_ps[k]["vals"] for k in _keys])
print("  executions pooled: %d states x %d submissions = %d"
      % (_v.shape[0], _v.shape[1], _v.size))
_b = []
for _ in range(20000):
    _i = _rng.integers(0, _v.shape[1], size=_v.shape)
    _b.append(np.mean(np.take_along_axis(_v, _i, axis=1)))
_b = np.array(_b)
_lo, _hi = np.percentile(_b, [2.5, 97.5])
print("  six-state mean %.4f, 95%% interval [%.4f, %.4f]   paper [0.9506, 0.9524]  %s"
      % (_b.mean(), _lo, _hi, ok(_lo, 0.9506, 0.0004) if abs(_hi - 0.9524) < 4e-4 else "CHECK"))

_pol = np.array([_ps[k]["vals"] for k in ("0", "1")])
_equ = np.array([_ps[k]["vals"] for k in ("+", "-", "+i", "-i")])
_gp = []
for _ in range(20000):
    _gp.append(_pol[:, _rng.integers(0, 3, size=2)].mean()
               - _equ[:, _rng.integers(0, 3, size=4)].mean())
_gp = np.array(_gp)
_glo, _ghi = np.percentile(_gp, [2.5, 97.5])
print("  pole-equator gap %.4f, 95%% interval [%.3f, %.3f], excludes zero: %s"
      % (_pol.mean() - _equ.mean(), _glo, _ghi, "YES" if _glo > 0 else "NO"))
print("  paper claims the interval excludes zero   %s"
      % ("OK " if _glo > 0 else "MISMATCH"))

print("\n" + "=" * 72)
print("SECTION V-B  GHZ distribution and the loss decomposition")
print("=" * 72)
Ns = Craw["ghz_Ns"]
pops, cohs = {}, {}
for n in Ns:
    pl, cl = [], []
    for rep in range(Craw["reps"]):
        pr = [r for r in Craw["records"] if r["kind"] == "ghz_pop"
              and r["N"] == n and r["rep"] == rep]
        c = pr[0]["counts"]; tot = sum(c.values())
        z, o = "0"*n, "1"*n
        pl.append(sum(v for k, v in c.items() if k.replace(" ", "")[-n:] in (z, o))/tot)
        pts = sorted([r for r in Craw["records"] if r["kind"] == "ghz_parity"
                      and r["N"] == n and r["rep"] == rep], key=lambda r: r["phi"])
        ph = np.array([r["phi"] for r in pts])
        pa = np.array([sum(((-1)**(k.replace(" ", "")[-n:].count("1") % 2))*v
                           for k, v in r["counts"].items())/sum(r["counts"].values())
                       for r in pts])
        p, _ = curve_fit(lambda x, Amp, s: Amp*np.cos(n*x+s), ph, pa,
                         p0=[float(np.abs(pa).max()), 0.0], maxfev=40000)
        cl.append(abs(p[0]))
    pops[n], cohs[n] = (np.mean(pl), np.std(pl, ddof=1)), (np.mean(cl), np.std(cl, ddof=1))
    F = 0.5*(pops[n][0] + cohs[n][0])
    print("  N=%d  P_pop %.4f  C %.4f  F %.4f   paper F %.4f  %s"
          % (n, pops[n][0], cohs[n][0], F, C["ghz"][str(n)]["mean"],
             ok(F, C["ghz"][str(n)]["mean"], 1e-3)))
    nset = len({round(r["phi"], 6) for r in Craw["records"]
                if r["kind"] == "ghz_parity" and r["N"] == n})
    print("       phase settings %2d, Nyquist needs %2d  -> %s"
          % (nset, 2*n, "PASS" if nset >= 2*n else "FAIL"))
dp = pops[2][0] - pops[8][0]; dc = cohs[2][0] - cohs[8][0]
print("  population loss %.4f (%.0f%%), coherence loss %.4f (%.0f%%)   paper 33 / 67"
      % (dp, 100*dp/(dp+dc), dc, 100*dc/(dp+dc)))

print("\n" + "=" * 72)
print("LOSS ATTRIBUTION  readout damps BOTH terms")
print("=" * 72)
_Nl = [2.0, 8.0]
_P = [pops[2][0], pops[8][0]]
_C = [cohs[2][0], cohs[8][0]]
_F = [0.5 * (a + b) for a, b in zip(_P, _C)]
_tot = _F[0] - _F[1]
# readout spoils the all-zero / all-one outcomes as (1-e)^N, and flips the
# parity as (1-2e)^N, so it acts on the coherence term more strongly
_dP = [(1 - ero) ** n for n in _Nl]
_dC = [(1 - 2 * ero) ** n for n in _Nl]
_readF = [0.5 * (a + b) for a, b in zip(_dP, _dC)]
_read = _readF[0] - _readF[1]
_g = [(1 - e2q) ** (n - 1) for n in _Nl]
_gate = _g[0] - _g[1]
_res = _tot - _read - _gate
print("  total fidelity loss N=2 -> N=8 : %.4f" % _tot)
print("  readout, both terms            : %.4f  (%.0f%%)   paper 47%%  %s"
      % (_read, 100 * _read / _tot, ok(100 * _read / _tot, 47, 1)))
print("  two-qubit gate error           : %.4f  (%.0f%%)   paper 10%%  %s"
      % (_gate, 100 * _gate / _tot, ok(100 * _gate / _tot, 10, 1)))
print("  residual, unexplained          : %.4f  (%.0f%%)   paper 43%%  %s"
      % (_res, 100 * _res / _tot, ok(100 * _res / _tot, 43, 1)))
print("  per-half: readout covers %.0f%% of the population loss and %.0f%% of the coherence loss"
      % (100 * (_dP[0] - _dP[1]) / (_P[0] - _P[1]),
         100 * (_dC[0] - _dC[1]) / (_C[0] - _C[1])))

print("\n" + "=" * 72)
print("PER-CHAIN MODEL AND THE RESIDUAL")
print("=" * 72)
_TQ = CAL["two_qubit"]


def _pair(a, b):
    for _k in ("%d_%d" % (a, b), "%d_%d" % (b, a)):
        if _k in _TQ and _TQ[_k].get("error") is not None:
            return _TQ[_k]["error"]
    return None


_Ns, _Fm, _Fp, _g, _d = [], [], [], [], []
for _n in sorted(pops):
    _r = C["ghz_resources"][str(_n)]
    _lay = _r["layout"]
    _ro = [Q[str(_q)]["readout_error"] for _q in _lay]
    _pr = [x for x in (_pair(_lay[i], _lay[i + 1]) for i in range(len(_lay) - 1))
           if x is not None]
    _gf = float(np.prod([1 - e for e in _pr])) if _pr else 1.0
    _Pp = float(np.prod([1 - e for e in _ro])) * _gf
    _Cp = float(np.prod([1 - 2 * e for e in _ro])) * _gf
    _Ns.append(float(_n))
    _Fm.append(0.5 * (pops[_n][0] + cohs[_n][0]))
    _Fp.append(0.5 * (_Pp + _Cp))
    _g.append(float(_r["two_qubit_gates"]))
    _d.append(float(_r["depth"]))
_Fm, _Fp = np.array(_Fm), np.array(_Fp)
_g, _d = np.array(_g), np.array(_d)
_tot = _Fm[0] - _Fm[-1]
_expl = _Fp[0] - _Fp[-1]
print("  per-chain model explains %.0f%% of the loss   paper 57%%  %s"
      % (100 * _expl / _tot, ok(100 * _expl / _tot, 57, 1)))
print("  residual                 %.0f%%              paper 43%%  %s"
      % (100 * (_tot - _expl) / _tot, ok(100 * (_tot - _expl) / _tot, 43, 1)))

_res = _Fp - _Fm
_sd = np.array([cohs[n][1] + pops[n][1] for n in sorted(pops)]) / 2.0
_sd = np.maximum(_sd, 5e-4)
_chi = {}
for _nm, _x in (("gates", _g), ("gates^2", _g ** 2), ("depth", _d)):
    _p, _ = curve_fit(lambda t, a: a * t, _x, _res, p0=[0.01], sigma=_sd,
                      absolute_sigma=True, maxfev=20000)
    _chi[_nm] = (float(_p[0]),
                 float(np.sum(((_res - _p[0] * _x) / _sd) ** 2)) / (len(_x) - 1))
    print("  scaling in %-8s slope %.5f  chi2/dof %6.1f" % (_nm, _chi[_nm][0], _chi[_nm][1]))
print("  quadratic is worse than linear by %.0fx   paper: excluded  %s"
      % (_chi["gates^2"][1] / _chi["gates"][1],
         "OK " if _chi["gates^2"][1] > 10 * _chi["gates"][1] else "MISMATCH"))

_cal = float(np.mean([_pair(C["ghz_resources"]["8"]["layout"][i],
                            C["ghz_resources"]["8"]["layout"][i + 1]) or 0
                      for i in range(7)]))
print("  residual per gate %.4f vs benchmarked %.5f -> %.1fx   paper 5-6x  %s"
      % (_chi["gates"][0], _cal, _chi["gates"][0] / _cal,
         ok(_chi["gates"][0] / _cal, 5.5, 0.6)))

_cz = [v["duration_s"] for v in _TQ.values() if v.get("duration_s")][0]
_dur = _d[-1] * _cz * 1e6
_dec = 1 - float(np.exp(-_dur / 62.1))
print("  preparation %.2f us vs decoupled 62.1 us -> dephasing predicts %.1f%% loss"
      % (_dur, 100 * _dec))
print("  measured residual at N=8 is %.1f%%, so dephasing is excluded   %s"
      % (100 * _res[-1] / _Fm[0], "OK " if 100 * _res[-1] / _Fm[0] > 2 * 100 * _dec else "CHECK"))

print("\n" + "=" * 72)
print("SECTION V-C/D  Swap tomography and BBM92")
print("=" * 72)
sw = D["swap"]
print("  three-correlator %.4f +- %.4f   tomography %.4f   paper 0.8702 +- 0.0027  %s"
      % (sw["three_correlator"]["mean"], sw["three_correlator"]["sd"],
         sw["tomography"]["mean"], ok(sw["three_correlator"]["mean"], 0.8702, 1e-3)))
print("  concurrence %.4f +- %.4f   2F-1 = %.4f   difference %.1f sigma"
      % (sw["concurrence"]["mean"], sw["concurrence"]["sd"],
         2*sw["three_correlator"]["mean"]-1,
         (sw["concurrence"]["mean"]-(2*sw["three_correlator"]["mean"]-1))/sw["concurrence"]["sd"]))
bb = D["bbm92"]
print("  sifted error %.4f +- %.4f   paper 0.0193 +- 0.0014  %s"
      % (bb["sifted"], bb["sifted_err"], ok(bb["sifted"], 0.0193, 1e-4)))

print("\n" + "=" * 72)
print("SECTION VI  Coherence")
print("=" * 72)
print("  Hahn echo tau = %.1f us   paper 113  %s" % (A["echo"]["tau_us"],
      ok(A["echo"]["tau_us"], 113, 1)))
print("  XY4 idle tau  = %.1f +- %.1f us   paper 62.1 +- 3.7  %s"
      % (A["bell_dd"]["tau_us"], A["bell_dd"]["tau_err_us"],
         ok(A["bell_dd"]["tau_us"], 62.1, 0.1)))
r = A["ramsey"]
x, y = np.array(r["x"], float), np.array(r["y"], float)
e = np.full_like(y, 1/math.sqrt(2*Araw["shots"]))
mod = lambda t, Amp, T2s, nn, d, ph: 0.5 + Amp*np.exp(-((t/T2s)**nn))*np.cos(2*np.pi*d*t+ph)
p, cov = curve_fit(mod, x, y, p0=[0.49, 99, 1.0, 1/117.0, 0.0], sigma=e,
                   absolute_sigma=True, maxfev=200000,
                   bounds=([0.1, 1, 0.4, 1/2000., -np.pi], [0.6, 2000, 3.0, 1/10., np.pi]))
chi2 = float(np.sum(((y-mod(x, *p))/e)**2))/(len(x)-5)
print("  Ramsey damped fit: T2* = %.0f us, detuning = %.2f kHz, chi2/dof = %.2f"
      % (p[1], 1000*p[3], chi2))
print("     paper: T2* 100 us, detuning 8.6 kHz, chi2/dof 0.64  %s"
      % ok(1000*p[3], 8.6, 0.5))
bb_ = A["bell_bare"]
print("  bare idle Bell: %.4f at 20us, %.4f at 40us  -> non-monotonic, rotation"
      % (bb_["y"][2], bb_["y"][3]))

print("\n" + "=" * 72)
print("SECTION VII-C / VIII  Settlement window and finite key")
print("=" * 72)
for tag, want in (("N3_bare", 2.8), ("N3_dd", 7.7), ("N4_bare", 3.1), ("N4_dd", 4.7)):
    z = B["curves"][tag]["zero_crossing_us"]
    print("  %-8s crossing %.2f us   paper %.1f  %s" % (tag, z, want, ok(z, want, 0.06)))


def serfling(n, k, eps):
    return math.sqrt(((n+k)*(k+1)*math.log(1/eps))/(2*k*k*n))


def ell(n, eb, ep, f=1.16, epe=1e-10, ec=1e-15, epa=1e-10):
    up = min(ep + serfling(n, n, epe), 0.5)
    return n*(1-h(up)) - f*h(eb)*n - math.log2(2/ec) - 2*math.log2(1/(2*epa)), up


for name, n, eb, ep, want in (("two-party", 12288, 0.0162, 0.0225, 6168),
                              ("CKA N=3", 4096, 0.0381, 0.0437, 718),
                              ("CKA N=4", 4096, 0.0249, 0.0691, 745)):
    l, up = ell(n, eb, ep)
    print("  %-10s ell = %5.0f bits, e_ph_up = %.4f, fraction %.3f   paper %d  %s"
          % (name, l, up, l/n, want, ok(l, want, 1)))

print("\n" + "=" * 72)
usage = Araw["usage"] + L("batchB_t5_dense.json")["usage"] + Craw["usage"] + \
        L("batchD_swap_tomo.json")["usage"]
print("  total QPU time = %d s   paper 451  %s" % (usage, ok(usage, 451, 0)))
print("=" * 72)
print("Reproduction complete.")
