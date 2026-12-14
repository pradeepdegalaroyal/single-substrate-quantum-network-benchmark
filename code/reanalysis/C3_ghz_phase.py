"""C3 (a): fitted GHZ phase, fixed-target fidelity and phase-maximised fidelity.

Reads the archived Batch C raw counts (read-only) and, for every N and every
repetition, fits the parity fringe

    E(phi) = a cos(N phi) + b sin(N phi) + off          (linear least squares)

Circuit convention (step4_fidelities.ghz_parity): rz(phi) then H on every qubit,
then Z readout.  Per qubit this measures  M(phi) = cos(phi) X - sin(phi) Y
= e^{i phi}|0><1| + e^{-i phi}|1><0|, so

    E(phi) = 2 Re[ e^{-i N phi} rho_{0..0,1..1} ] + (terms at frequencies |N-2k|<N)
           = 2|rho01| cos(N phi - theta),   theta = arg rho_{0..0,1..1}

Hence a = 2 Re rho01, b = 2 Im rho01, C = sqrt(a^2+b^2) = 2|rho01|,
theta = atan2(b, a).  Fixed-target fidelity to GHZ+ is (P + a)/2 = (P + C cos theta)/2;
the phase-maximised fidelity max_theta' F(GHZ_theta') is (P + C)/2 (the paper's value).

Also reports: (i) the original analysis' nonlinear fit (amp, phase, offset) to
confirm it is identical, (ii) the reproduce.py variant without offset, (iii) a
sensitivity fit that adds the next harmonic N-2 (the grid spans one N-period only,
so lower harmonics are not orthogonal to cos N phi on it).

Usage: python -I C3_ghz_phase.py
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json
import os

import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW = os.path.join(paths.FIRST,
                   "batchC_fidelities.json")


def parity(counts, n):
    tot = sum(counts.values())
    s = sum(v * (-1) ** (k.replace(" ", "")[-n:].count("1") % 2) for k, v in counts.items())
    return s / tot, tot


def pops(counts, n):
    tot = sum(counts.values())
    z, o = "0" * n, "1" * n
    p0 = sum(v for k, v in counts.items() if k.replace(" ", "")[-n:] == z) / tot
    p1 = sum(v for k, v in counts.items() if k.replace(" ", "")[-n:] == o) / tot
    return p0, p1, tot


def linfit(phis, E, w, n, extra_harm=False):
    cols = [np.cos(n * phis), np.sin(n * phis), np.ones_like(phis)]
    if extra_harm and n - 2 > 0:
        cols += [np.cos((n - 2) * phis), np.sin((n - 2) * phis)]
    A = np.vstack(cols).T
    W = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(A * W[:, None], E * W, rcond=None)
    cov = np.linalg.inv((A * w[:, None]).T @ A)
    return coef, cov


def main():
    d = json.load(open(RAW))
    recs = d["records"]
    out = {"job_id": d["job_id"], "shots": d["shots"], "per_N": {}}
    print("Batch C job", d["job_id"], " shots", d["shots"], " reps", d["reps"])
    print("Convention: E(phi) = C cos(N phi - theta), theta = arg rho_{0..0,1..1}")
    hdr = ("N rep    P_pop    C      theta(deg) +/-se   F_fixed   F_max    "
           "F_orig   C_noOff  C_harm")
    print(hdr)
    for n in d["ghz_Ns"]:
        rows = []
        for rep in range(d["reps"]):
            pr = [r for r in recs if r["kind"] == "ghz_pop" and r["N"] == n and r["rep"] == rep][0]
            p0, p1, _ = pops(pr["counts"], n)
            P = p0 + p1
            pts = sorted([r for r in recs if r["kind"] == "ghz_parity" and r["N"] == n
                          and r["rep"] == rep], key=lambda r: r["k"])
            phis = np.array([r["phi"] for r in pts])
            Es, ns = zip(*[parity(r["counts"], n) for r in pts])
            E = np.array(Es)
            var = np.clip(1 - E ** 2, 1e-4, None) / np.array(ns)
            # unweighted, as in the original analysis
            coef, _ = linfit(phis, E, np.ones_like(E), n)
            a, b, off = coef
            # shot-noise covariance of the unweighted estimator
            A = np.vstack([np.cos(n * phis), np.sin(n * phis), np.ones_like(phis)]).T
            G = np.linalg.pinv(A)
            cov = G @ np.diag(var) @ G.T
            C = float(np.hypot(a, b))
            theta = float(np.arctan2(b, a))
            # delta-method s.e. on theta and C
            J_th = np.array([-b, a, 0.0]) / C ** 2
            J_C = np.array([a, b, 0.0]) / C
            se_th = float(np.sqrt(J_th @ cov @ J_th))
            se_C = float(np.sqrt(J_C @ cov @ J_C))
            se_a = float(np.sqrt(cov[0, 0]))
            # original analyze_batchC.py nonlinear fit
            f = lambda x, amp, ph, o: amp * np.cos(n * x + ph) + o
            po, _ = curve_fit(f, phis, E, p0=[max(abs(E).max(), 0.05), 0.0, 0.0], maxfev=20000)
            # reproduce.py variant (no offset)
            g = lambda x, amp, s: amp * np.cos(n * x + s)
            pg, _ = curve_fit(g, phis, E, p0=[float(np.abs(E).max()), 0.0], maxfev=40000)
            # sensitivity: add harmonic N-2
            ch, _ = linfit(phis, E, np.ones_like(E), n, extra_harm=True)
            C_h = float(np.hypot(ch[0], ch[1]))
            th_h = float(np.arctan2(ch[1], ch[0]))
            row = {"rep": rep, "p0": p0, "p1": p1, "P": P, "a_2Re": float(a), "b_2Im": float(b),
                   "offset": float(off), "C": C, "se_C": se_C, "theta_rad": theta,
                   "theta_deg": np.degrees(theta), "se_theta_deg": np.degrees(se_th),
                   "F_fixed": 0.5 * (P + a), "se_F_fixed_shot": 0.5 * se_a,
                   "F_max": 0.5 * (P + C), "F_orig": 0.5 * (P + abs(po[0])),
                   "C_orig_nl": float(abs(po[0])), "C_no_offset": float(abs(pg[0])),
                   "C_with_harmN-2": C_h, "theta_deg_with_harmN-2": np.degrees(th_h),
                   "nphi": int(len(phis))}
            rows.append(row)
            print("%d  %d   %.4f  %.4f  %7.2f   %5.2f    %.4f   %.4f   %.4f   %.4f  %.4f"
                  % (n, rep, P, C, row["theta_deg"], row["se_theta_deg"], row["F_fixed"],
                     row["F_max"], row["F_orig"], row["C_no_offset"], C_h))
        agg = {}
        for key in ("P", "C", "theta_deg", "F_fixed", "F_max", "F_orig", "C_no_offset",
                    "C_with_harmN-2", "theta_deg_with_harmN-2"):
            v = np.array([r[key] for r in rows])
            agg[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                        "min": float(v.min()), "max": float(v.max())}
        out["per_N"][str(n)] = {"reps": rows, "agg": agg}
    print("\nSummary (mean +/- sd over 3 in-job repetitions)")
    print("N   theta(deg)        C               F_fixed(GHZ+)     F_max-over-phase  F_paper")
    for n in d["ghz_Ns"]:
        a = out["per_N"][str(n)]["agg"]
        print("%d  %7.2f +/- %5.2f  %.4f +/- %.4f  %.4f +/- %.4f   %.4f +/- %.4f   %.4f"
              % (n, a["theta_deg"]["mean"], a["theta_deg"]["sd"], a["C"]["mean"], a["C"]["sd"],
                 a["F_fixed"]["mean"], a["F_fixed"]["sd"], a["F_max"]["mean"], a["F_max"]["sd"],
                 a["F_orig"]["mean"]))
    dst = os.path.join(paths.OUT_REANA, "C3_ghz_phase_out.json")
    json.dump(out, open(dst, "w"), indent=1, default=float)
    print("\nwrote", dst)


if __name__ == "__main__":
    main()
