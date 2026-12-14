# -*- coding: utf-8 -*-
"""C4 reanalysis: finite-key lengths for BBM92 and GHZ conference keys.

Finite-key analysis .

Everything here is a PROJECTED KEY LENGTH UNDER A STATIONARY I.I.D. NOISE
ASSUMPTION. The first-campaign data were taken in fixed basis blocks (one circuit per
basis setting), not with per-round random basis choice, so the random-sampling
premise of the Serfling-type bounds is assumed, not established.
Error correction, verification and privacy amplification were NOT executed;
only their cost is charged.

Formulas used (all checked against the arXiv sources):
  [T12] M. Tomamichel, C.C.W. Lim, N. Gisin, R. Renner, Nat. Commun. 3, 634 (2012),
        arXiv:1103.4130.
        Main text Eq. (2):
          l <= n(q - h(Q_tol + mu)) - leak_EC - log2(2/(eps_sec^2 eps_cor)),
          mu = sqrt((n+k)/(n k) * (k+1)/k * ln(4/eps_sec)).
        Supplementary Note 1, Theorem 2 (tighter):
          l <= max_{eps, epsbar: 2 eps + epsbar <= eps_sec}
               floor[ n(q - h(Q_tol + mu(eps))) - 2 log2(1/(2 epsbar))
                      - leak_EC - log2(2/eps_cor) ],
          mu(eps) = sqrt((n+k)/(n k) * (k+1)/k * ln(1/eps)).
        Protocol is eps_cor-correct and eps_sec-secret, so eps_cor + eps_sec secure.
        Their own simulation uses leak_EC = 1.1 n h(Q_tol).
  [G18] F. Grasselli, H. Kampermann, D. Bruss, New J. Phys. 20, 113014 (2018),
        arXiv:1807.04472 (v4). N-BB84 protocol, Theorem 3, Eq. (7):
          l = n[1 - h(Q_X^m + 2 xi(eps_x,n,m)) - max_i h(Q_ABi^m + 2 xi(eps_z,n,m))]
              - log2(2(N-1)/eps_EC) - 2 log2((1 - 2(N-1) eps_PE)/(2 eps_PA)),
          eps_tot = 2 eps_PE + eps_EC + eps_PA,
          eps_PE  = sqrt((N-1) eps_z + eps_x)                       (Eq. 8)
          xi(eps,n,m) = sqrt((n+m)(m+1)/(8 n m^2) ln(1/eps))          (Eq. 9)
        n = L - 2m key rounds, m Z-rounds and m X-rounds for estimation.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = paths.FIRST
B = json.load(open(os.path.join(RES, "batchB_t5_dense.json")))
D = json.load(open(os.path.join(RES, "batchD_swap_tomo.json")))
LN2 = math.log(2)


def h(x):
    """Truncated binary entropy (T12 footnote): h(x)=1 for x >= 1/2."""
    if x <= 0:
        return 0.0
    if x >= 0.5:
        return 1.0
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)


def se(p, n):
    return math.sqrt(p * (1 - p) / n)


def eps_grid(total, pts=400):
    return np.logspace(math.log10(total) - 12, math.log10(total) - 1e-9, pts)


# ---------------------------------------------------------------- formulas
def mu_T12_main(n, k, eps_sec):
    return math.sqrt((n + k) / (n * k) * (k + 1) / k * math.log(4 / eps_sec))


def mu_T12(n, k, eps):
    return math.sqrt((n + k) / (n * k) * (k + 1) / k * math.log(1 / eps))


def ell_T12_main(n, k, qtol, leak, eps_sec, eps_cor):
    """T12 main text Eq. (2), q = 1."""
    return n * (1 - h(qtol + mu_T12_main(n, k, eps_sec))) - leak \
        - math.log2(2 / (eps_sec ** 2 * eps_cor))


def ell_T12_thm(n, k, qtol, leak, eps_sec, eps_cor):
    """T12 Supplementary Theorem 2, q = 1, optimised split 2 eps + epsbar = eps_sec."""
    best = (-1e99, None)
    for eps in eps_grid(eps_sec / 2):
        epsbar = eps_sec - 2 * eps
        if epsbar <= 0:
            continue
        v = n * (1 - h(qtol + mu_T12(n, k, eps))) - 2 * math.log2(1 / (2 * epsbar)) \
            - leak - math.log2(2 / eps_cor)
        if v > best[0]:
            best = (v, (eps, epsbar, mu_T12(n, k, eps)))
    return math.floor(best[0]), best[1]


def xi(eps, n, m):
    return math.sqrt((n + m) * (m + 1) / (8 * n * m * m) * math.log(1 / eps))


def ell_G18(N, n, mx, mz, QX, QAB, eps_tot, eps_EC):
    """G18 Theorem 3 / Eq. (7). If mx == mz this is the theorem verbatim.
    If mx != mz we apply their Lemma (appendix 'Quantifying the channel's noise')
    separately to the X string (n, mx) and the Z strings (n, mz): ADAPTATION, flagged.
    Optimises the split of eps_tot - eps_EC = 2 eps_PE + eps_PA and eps_PE^2 =
    (N-1) eps_z + eps_x (we take eps_x = (N-1) eps_z = eps_PE^2 / 2)."""
    best = (-1e99, None)
    rest = eps_tot - eps_EC
    for ePE in eps_grid(rest / 2):
        ePA = rest - 2 * ePE
        if ePA <= 0 or 2 * (N - 1) * ePE >= 1:
            continue
        ex = ePE ** 2 / 2
        ez = ePE ** 2 / (2 * (N - 1))
        dX = 2 * xi(ex, n, mx)
        dZ = 2 * xi(ez, n, mz)
        v = n * (1 - h(QX + dX) - max(h(q + dZ) for q in QAB)) \
            - math.log2(2 * (N - 1) / eps_EC) \
            - 2 * math.log2((1 - 2 * (N - 1) * ePE) / (2 * ePA))
        if v > best[0]:
            best = (v, dict(eps_PE=ePE, eps_PA=ePA, eps_x=ex, eps_z=ez, dX=dX, dZ=dZ))
    return math.floor(best[0]), best[1]


def ell_G18_practical(N, n, mx, QX, QAB, eps_tot, eps_EC, f=1.16):
    """PROJECTION, not a theorem of G18 as stated. G18 Theorem 1 (Eq. 4) with
    eps_rob = 0 (most conservative PA term), min-entropy bound of G18 appendix
    (label min-entropy-NBB84): n[1 - h(Q_X^m + 2 xi(eps_x, n, m_X))] with smoothing
    eps_PE = sqrt(eps_x) (X string only, Lemma thm-PE), and the leakage set to the
    syndrome cost of a practical one-way code sent identically to all Bobs,
    f n max_i h(Q_ABi), plus the verification term log2(2(N-1)/eps_EC) of Eq. (5).
    All n Z rounds become key (bit errors are revealed by EC, as in T12)."""
    best = (-1e99, None)
    rest = eps_tot - eps_EC
    for ePE in eps_grid(rest / 2):
        ePA = rest - 2 * ePE
        if ePA <= 0:
            continue
        dX = 2 * xi(ePE ** 2, n, mx)
        v = n * (1 - h(QX + dX)) - f * n * max(h(q) for q in QAB)             - math.log2(2 * (N - 1) / eps_EC) - 2 * math.log2(1 / (2 * ePA))
        if v > best[0]:
            best = (v, dict(eps_PE=ePE, eps_PA=ePA, dX=dX))
    return math.floor(best[0]), best[1]


def ell_manuscript(n, eb, ep, f=1.16, epe=1e-10, ec=1e-15, epa=1e-10):
    """Manuscript Eq. (finitekey) exactly as in reproduce.py."""
    g = math.sqrt(((n + n) * (n + 1) * math.log(1 / epe)) / (2 * n * n * n))
    up = min(ep + g, 0.5)
    return n * (1 - h(up)) - f * h(eb) * n - math.log2(2 / ec) - 2 * math.log2(1 / (2 * epa)), g


# ---------------------------------------------------------------- data: BBM92
def bbm92():
    recs = [r for r in D["records"] if r["kind"] == "bbm92"]
    out = {}
    for b in ("Z", "X"):
        rr = [r for r in recs if r["b0"] == b and r["b1"] == b]
        per = []
        for r in sorted(rr, key=lambda r: r["rep"]):
            c = r["counts"]
            tot = sum(c.values())
            err = c.get("01", 0) + c.get("10", 0)
            per.append((r["rep"], err, tot))
        E = sum(p[1] for p in per); T = sum(p[2] for p in per)
        out[b] = dict(err=E, tot=T, Q=E / T, se=se(E / T, T), per_rep=per)
    return out


# ---------------------------------------------------------------- data: GHZ CKA
def bits_party(key, N):
    """Qiskit little-endian: party j (circuit qubit j) is character key[-1-j]."""
    b = key.replace(" ", "")[-N:]
    return [int(b[-1 - j]) for j in range(N)]


def cka(N, use_dd_copies):
    recs = [r for r in B["records"] if r["N"] == N and r["delay_us"] == 0
            and (use_dd_copies or not r["dd"])]
    res = {}
    zr = [r for r in recs if r["basis"] == "Z"]
    xr = [r for r in recs if r["basis"] == "X"]
    # Z basis: disagreement of party i with party 0 (the GHZ root, Alice)
    tot = 0; dis = np.zeros(N); anydis = 0; avg_ref_last = 0.0
    per_copy = []
    for r in zr:
        t_c = 0; d_c = np.zeros(N)
        for k, v in r["counts"].items():
            p = bits_party(k, N)
            tot += v; t_c += v
            for i in range(1, N):
                if p[i] != p[0]:
                    dis[i] += v; d_c[i] += v
            if any(p[i] != p[0] for i in range(1, N)):
                anydis += v
            # analyze_batchB definition: mean disagreement with b[0] = party N-1
            avg_ref_last += v * sum(1 for i in range(N - 1) if p[i] != p[N - 1]) / (N - 1)
        per_copy.append(dict(rep=r["rep"], dd=r["dd"], tot=t_c,
                             Q=[d_c[i] / t_c for i in range(1, N)]))
    res["nZ"] = tot
    res["Q_AB"] = [dis[i] / tot for i in range(1, N)]
    res["Q_AB_se"] = [se(dis[i] / tot, tot) for i in range(1, N)]
    res["Q_Z_any"] = anydis / tot
    res["Q_bit_paper_def"] = avg_ref_last / tot
    res["Z_per_copy"] = per_copy
    # X basis: parity
    tot = 0; odd = 0; per_copy = []
    for r in xr:
        t_c = 0; o_c = 0
        for k, v in r["counts"].items():
            p = bits_party(k, N)
            tot += v; t_c += v
            if sum(p) % 2:
                odd += v; o_c += v
        per_copy.append(dict(rep=r["rep"], dd=r["dd"], tot=t_c, QX=o_c / t_c))
    res["nX"] = tot
    res["Q_X"] = odd / tot
    res["Q_X_se"] = se(odd / tot, tot)
    res["X_per_copy"] = per_copy
    return res


def homogeneity(errs, tots):
    """Pearson chi-square test that all copies share one error rate."""
    from scipy.stats import chi2
    errs = np.array(errs, float); tots = np.array(tots, float)
    p = errs.sum() / tots.sum()
    exp_e = tots * p; exp_c = tots * (1 - p)
    x2 = float(np.sum((errs - exp_e) ** 2 / exp_e + ((tots - errs) - exp_c) ** 2 / exp_c))
    dof = len(errs) - 1
    return x2, dof, float(chi2.sf(x2, dof))


# ---------------------------------------------------------------- main
def main():
    f = 1.16
    EPS_SEC, EPS_COR = 1e-10, 1e-15
    print("=" * 78)
    print("C4 finite-key reanalysis. All lengths are PROJECTED key lengths under a")
    print("stationary i.i.d. noise assumption. EC, verification and PA were NOT run.")
    print("=" * 78)

    # ---------- BBM92
    bb = bbm92()
    QZ, QX = bb["Z"]["Q"], bb["X"]["Q"]
    n, k = bb["Z"]["tot"], bb["X"]["tot"]
    print("\nBBM92 (batch D, job %s, qubits 127-137)" % D["job_id"])
    for b in ("Z", "X"):
        d = bb[b]
        print("  %s%s: %d errors / %d = %.4f +- %.4f (binomial)   per copy: %s"
              % (b, b, d["err"], d["tot"], d["Q"], d["se"],
                 ", ".join("rep%d %.4f" % (p[0], p[1] / p[2]) for p in d["per_rep"])))
        x2, dof, pv = homogeneity([p[1] for p in d["per_rep"]], [p[2] for p in d["per_rep"]])
        print("      homogeneity across copies: chi2 = %.2f, dof %d, p = %.3f" % (x2, dof, pv))

    l_old, g_old = ell_manuscript(n, QZ, QX)
    l_old4, _ = ell_manuscript(n, round(QZ, 4), round(QX, 4))
    print("\n  [old] manuscript Eq.(finitekey): gamma = %.4f, l = %.1f bits (raw-count rates), "
          "%.1f bits (rates rounded to 4 d.p., as in reproduce.py)" % (g_old, l_old, l_old4))
    eps_implied = math.sqrt(1e-10)
    print("        its gamma equals T12 mu(eps) with eps = sqrt(eps_PE) = %.0e, so in T12"
          % eps_implied)
    print("        terms eps_sec = 2*eps + epsbar = %.2e (not 1e-10)" % (2 * eps_implied + 1e-10))
    print("        check: T12 mu(1e-5) = %.4f" % mu_T12(n, k, 1e-5))

    leak = f * n * h(QZ)
    lm = ell_T12_main(n, k, QX, leak, EPS_SEC, EPS_COR)
    lt, par = ell_T12_thm(n, k, QX, leak, EPS_SEC, EPS_COR)
    print("\n  [new] T12, key = %d Z rounds, test = %d X rounds, Q_tol = Q_X = %.4f" % (n, k, QX))
    print("        leak_EC = f n h(Q_Z) = %.1f bits (f = %.2f, estimated, not executed)" % (leak, f))
    print("        eps_sec = %.0e, eps_cor = %.0e, total eps = %.6e" % (EPS_SEC, EPS_COR, EPS_SEC + EPS_COR))
    print("        Eq.(2) main text: mu = %.4f, l = %d bits (fraction %.3f)"
          % (mu_T12_main(n, k, EPS_SEC), math.floor(lm), math.floor(lm) / n))
    print("        Supp. Thm 2     : mu = %.4f (eps = %.2e, epsbar = %.2e), l = %d bits (fraction %.3f)"
          % (par[2], par[0], par[1], lt, lt / n))
    print("        per total rounds n+k = %d: %.3f bits/round" % (n + k, lt / (n + k)))
    # sensitivity: +1 sigma on both error rates
    lt_hi, _ = ell_T12_thm(n, k, QX + bb["X"]["se"], f * n * h(QZ + bb["Z"]["se"]), EPS_SEC, EPS_COR)
    lt_lo, _ = ell_T12_thm(n, k, QX - bb["X"]["se"], f * n * h(QZ - bb["Z"]["se"]), EPS_SEC, EPS_COR)
    print("        sensitivity to +-1 sigma on (Q_Z, Q_X): %d .. %d bits" % (lt_hi, lt_lo))
    # sifted single-stream equivalent: same 24576 rounds, random bases with p_x = 1/(1+sqrt(k/n))
    # T12 protocol: matched-basis fraction pz^2 + px^2; with pz = px = 1/2 half are discarded.
    M = n + k
    best = None
    for pz in [0.5] + list(np.arange(0.52, 0.99, 0.02)):
        nz = int(M * pz * pz); nx = int(M * (1 - pz) * (1 - pz))
        l_s, _ = ell_T12_thm(nz, nx, QX, f * nz * h(QZ), EPS_SEC, EPS_COR)
        if pz == 0.5:
            print("        same %d rounds, independent random bases p_Z = 0.50 -> n = %d, k = %d, l = %d"
                  % (M, nz, nx, l_s))
        if best is None or l_s > best[0]:
            best = (l_s, pz, nz, nx)
    print("        same %d rounds, best biased p_Z = %.2f -> n = %d, k = %d, l = %d"
          % (M, best[1], best[2], best[3], best[0]))
    # one shared random basis per round (both parties use the same ancilla bit): no sifting loss
    best = None
    for pz in np.arange(0.30, 0.96, 0.02):
        nz = int(M * pz); nx = M - nz
        l_s, _ = ell_T12_thm(nz, nx, QX, f * nz * h(QZ), EPS_SEC, EPS_COR)
        if best is None or l_s > best[0]:
            best = (l_s, pz, nz, nx)
    print("        same %d rounds, one shared basis bit, best p_Z = %.2f -> n = %d, k = %d, l = %d"
          % (M, best[1], best[2], best[3], best[0]))
    # G18 with N = 2 as a cross-check (Z bit error also sampled)
    best = None
    for m in range(200, min(k, n // 2), 50):
        l2, p2 = ell_G18(2, n - m, k, m, QX, [QZ], EPS_SEC + EPS_COR, EPS_COR)
        if best is None or l2 > best[0]:
            best = (l2, m, p2)
    print("        cross-check G18 Eq.(7) N=2 (m_X = %d, m_Z = %d sacrificed): l = %d bits"
          % (k, best[1], best[0]))

    # ---------- CKA
    for N, old_n, old_eb, old_ep in ((3, 4096, 0.0381, 0.0437), (4, 4096, 0.0249, 0.0691)):
        print("\n" + "-" * 78)
        print("CKA N = %d (batch B, job %s), delay 0" % (N, B["job_id"]))
        l_old, g_old = ell_manuscript(old_n, old_eb, old_ep)
        print("  [old] manuscript: n = %d, e_bit = %.4f (mean), e_ph = %.4f, gamma = %.4f, l = %.0f"
              % (old_n, old_eb, old_ep, g_old, l_old))
        for use_dd, label in ((False, "dd=False copies only (as manuscript)"),
                              (True, "all four identical delay-0 copies")):
            c = cka(N, use_dd)
            print("  data: %s: Z rounds %d, X rounds %d" % (label, c["nZ"], c["nX"]))
            for i, (q, s) in enumerate(zip(c["Q_AB"], c["Q_AB_se"]), start=1):
                print("     Q_A,B%d (party %d vs party 0) = %.4f +- %.4f" % (i, i, q, s))
            print("     max_i Q_ABi = %.4f; mean_i = %.4f; paper's def (mean vs last party) = %.4f"
                  % (max(c["Q_AB"]), float(np.mean(c["Q_AB"])), c["Q_bit_paper_def"]))
            print("     Q_Z(any Bob differs from A) = %.4f;  Q_X (odd X-parity) = %.4f +- %.4f"
                  % (c["Q_Z_any"], c["Q_X"], c["Q_X_se"]))
            for i in range(N - 1):
                x2, dof, pv = homogeneity([pc["Q"][i] * pc["tot"] for pc in c["Z_per_copy"]],
                                          [pc["tot"] for pc in c["Z_per_copy"]])
                print("       copies homogeneity Q_AB%d: p = %.3f  (%s)" % (
                    i + 1, pv, ", ".join("%.4f" % pc["Q"][i] for pc in c["Z_per_copy"])))
            x2, dof, pv = homogeneity([pc["QX"] * pc["tot"] for pc in c["X_per_copy"]],
                                      [pc["tot"] for pc in c["X_per_copy"]])
            print("       copies homogeneity Q_X: p = %.3f  (%s)" % (
                pv, ", ".join("%.4f" % pc["QX"] for pc in c["X_per_copy"])))

            Lz, mx = c["nZ"], c["nX"]
            # (i) G18 Theorem 3 verbatim: equal m for X and Z; n = Lz - m; use only m X rounds
            best = None
            for m in range(64, min(mx, Lz // 2) + 1, 16):
                l3, p3 = ell_G18(N, Lz - m, m, m, c["Q_X"], c["Q_AB"], EPS_SEC + EPS_COR, EPS_COR)
                if best is None or l3 > best[0]:
                    best = (l3, m, p3)
            print("     [new-a] G18 Thm 3 verbatim (m_X = m_Z = %d, n = %d): l = %d bits, "
                  "2xi_X = %.4f, 2xi_Z = %.4f" % (best[1], Lz - best[1], best[0],
                                                     best[2]["dX"], best[2]["dZ"]))
            # (ii) adaptation: all X rounds for phase, m_Z of the Z rounds sacrificed
            best = None
            for m in range(64, Lz - 64, 16):
                l3, p3 = ell_G18(N, Lz - m, mx, m, c["Q_X"], c["Q_AB"], EPS_SEC + EPS_COR, EPS_COR)
                if best is None or l3 > best[0]:
                    best = (l3, m, p3)
            if best[0] <= 0:
                print("     [new-b] G18 Eq.(7), m_X = %d, any m_Z in 64..%d: no positive key "
                      "(best %d bits)" % (mx, Lz - 64, best[0]))
            else:
                print("     [new-b] G18 Eq.(7) with m_X = %d, m_Z = %d (n = %d): l = %d bits"
                      % (mx, best[1], Lz - best[1], best[0]))
            qa_hi = [q + s for q, s in zip(c["Q_AB"], c["Q_AB_se"])]
            qa_lo = [q - s for q, s in zip(c["Q_AB"], c["Q_AB_se"])]
            # (iii) practical-code projection
            lc, pc_ = ell_G18_practical(N, Lz, mx, c["Q_X"], c["Q_AB"], EPS_SEC + EPS_COR, EPS_COR)
            lch, _ = ell_G18_practical(N, Lz, mx, c["Q_X"] + c["Q_X_se"], qa_hi, EPS_SEC + EPS_COR, EPS_COR)
            lcl, _ = ell_G18_practical(N, Lz, mx, c["Q_X"] - c["Q_X_se"], qa_lo, EPS_SEC + EPS_COR, EPS_COR)
            print("     [new-c] practical-code projection (n = %d Z, m_X = %d): 2xi_X = %.4f, "
                  "leak = %.0f bits, l = %d bits (fraction %.3f, per total rounds %.3f), "
                  "+-1 sigma: %d .. %d" % (Lz, mx, pc_["dX"], f * Lz * max(h(q) for q in c["Q_AB"]),
                                          lc, lc / Lz, lc / (Lz + mx), lch, lcl))
            # what the manuscript would give with max_i instead of mean, same old gamma
            lmx, _ = ell_manuscript(Lz, max(c["Q_AB"]), c["Q_X"])
            print("     [old formula, max_i Q_ABi instead of mean]: l = %.0f bits" % lmx)


if __name__ == "__main__":
    main()
