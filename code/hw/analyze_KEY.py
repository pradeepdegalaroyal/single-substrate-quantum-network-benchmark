"""KEY group (X9): randomised-basis BBM92 and CKA N=3, 4 (C4 Sec 4.3 analysis).

  python -I analyze_KEY.py [--dry | --ideal | files...]

Per circuit, pooled over all job files (one stream per job, jobs concatenated):
  sifting from per-shot bitstrings ('bas', 'key'); Q_Z, Q_X (BBM92); Q_X and every Q_AB_i (CKA);
  basis bias vs programmed p_X (binomial test), lag-1 autocorrelation of basis bits,
  mismatched-basis disagreement (BBM92, expect 0.5), drift: K = 8 shot-index chunks per job
  (+ per job) chi-square homogeneity (C4_finite_key.homogeneity);
  key length: T12 Supp. Thm 2 (BBM92), G18 Thm 3 strict and practical projection (CKA),
  using C4_finite_key functions with the SIFTED counts; eps_tot = 1e-10 + 1e-15, f = 1.16.
Shot index = acquisition order is UNVERIFIED (C4); the chunk test is therefore indicative.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import binomtest
import _alib as A
import C4_finite_key as F

EPS_SEC, EPS_COR, FEC, K = 1e-10, 1e-15, 1.16, 8


def lag1(x):
    x = np.asarray(x, float)
    if x.std() == 0:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def chunks(err_mask, sel_mask, jobid):
    e, t = [], []
    for j in np.unique(jobid):
        idx = np.where(jobid == j)[0]
        for part in np.array_split(idx, K):
            s = sel_mask[part]
            e.append(int(err_mask[part][s].sum())); t.append(int(s.sum()))
    return e, t


def _hom(e, t):
    if sum(e) == 0 or min(t) == 0:
        return (0.0, len(e) - 1, 1.0)
    return F.homogeneity(e, t)


def stream(jobs, cid):
    bas, key, jid = [], [], []
    p = None
    for n, d in enumerate(jobs):
        r = [x for x in d["records"] if x["id"] == cid][0]
        p = r["params"]
        bas += r["bitstrings"]["bas"]; key += r["bitstrings"]["key"]; jid += [n] * len(r["bitstrings"]["bas"])
    # bitstring 'b_{m-1}...b_0' -> array [:, i] = bit i
    B = np.array([[int(c) for c in s[::-1]] for s in bas], int)
    Kk = np.array([[int(c) for c in s[::-1]] for s in key], int)
    return B, Kk, np.array(jid), p


def bbm92(jobs):
    B, Kk, jid, p = stream(jobs, "KEY_bbm92")
    a, b = B[:, 0], B[:, 1]
    err = Kk[:, 0] != Kk[:, 1]
    zz, xx, mis = (a == 0) & (b == 0), (a == 1) & (b == 1), a != b
    n, k = int(zz.sum()), int(xx.sum())
    QZ, QX = err[zz].mean(), err[xx].mean()
    px = 1 - p["p_Z"]
    o = {"M": len(a), "n_Z": n, "k_X": k, "Q_Z": float(QZ), "Q_X": float(QX),
         "mismatch_disagree": float(err[mis].mean()),
         "bias_A": float(a.mean()), "bias_B": float(b.mean()), "p_X": px,
         "bias_p": [binomtest(int(a.sum()), len(a), px).pvalue, binomtest(int(b.sum()), len(b), px).pvalue],
         "lag1": [lag1(a), lag1(b)], "corr_basis_A_B": float(np.corrcoef(a, b)[0, 1])}
    o["drift_QZ"] = _hom(*chunks(err, zz, jid))
    o["drift_QX"] = _hom(*chunks(err, xx, jid))
    o["per_job_QZ"] = [float(err[zz & (jid == j)].mean()) for j in np.unique(jid)]
    o["per_job_QX"] = [float(err[xx & (jid == j)].mean()) for j in np.unique(jid)]
    o["ell_T12"], _ = F.ell_T12_thm(n, k, QX, FEC * n * F.h(QZ), EPS_SEC, EPS_COR)
    return o


def cka(jobs, cid):
    B, Kk, jid, p = stream(jobs, cid)
    N = p["N"]
    x = B[:, 0] == 1
    z = ~x
    QAB = [float((Kk[z, 0] != Kk[z, i]).mean()) for i in range(1, N)]
    par = Kk.sum(axis=1) % 2 == 1                    # X rounds: GHZ+ has even X parity
    QX = float(par[x].mean())
    nZ, nX = int(z.sum()), int(x.sum())
    o = {"N": N, "M": len(x), "n_Z": nZ, "m_X": nX, "Q_X": QX, "Q_AB": QAB,
         "bias": float(x.mean()), "p_X": 1 - p["p_Z"],
         "bias_p": binomtest(int(x.sum()), len(x), 1 - p["p_Z"]).pvalue, "lag1": lag1(x)}
    o["drift_QX"] = _hom(*chunks(par, x, jid))
    o["drift_QAB"] = [_hom(*chunks(Kk[:, 0] != Kk[:, i], z, jid)) for i in range(1, N)]
    o["ell_practical"], _ = F.ell_G18_practical(N, nZ, nX, QX, QAB, EPS_SEC + EPS_COR, EPS_COR, FEC)
    # strict G18 Thm 3: sacrifice m_Z = m_X random Z rounds for the Q_AB estimate (seeded)
    rng = np.random.default_rng(20261130)
    zi = np.where(z)[0]
    mz = min(nX, len(zi) // 2)
    samp = rng.choice(zi, mz, replace=False)
    QABs = [float((Kk[samp, 0] != Kk[samp, i]).mean()) for i in range(1, N)]
    o["Q_AB_sample"] = QABs
    o["ell_G18_strict"], _ = F.ell_G18(N, nZ - mz, nX, mz, QX, QABs, EPS_SEC + EPS_COR, EPS_COR)
    return o


def analyse(jobs):
    return {"bbm92": bbm92(jobs), "cka3": cka(jobs, "KEY_cka3"), "cka4": cka(jobs, "KEY_cka4"),
            "files": [d["_file"] for d in jobs]}


def report(o):
    print("files:", *o["files"], sep="\n  ")
    b = o["bbm92"]
    print("BBM92 (127,137): M %d, sifted Z %d, X %d" % (b["M"], b["n_Z"], b["k_X"]))
    print("  Q_Z %.4f  Q_X %.4f  per job Q_Z %s Q_X %s" % (b["Q_Z"], b["Q_X"], np.round(b["per_job_QZ"], 4),
                                                          np.round(b["per_job_QX"], 4)))
    print("  mismatched-basis disagreement %.4f (expect 0.5)" % b["mismatch_disagree"])
    print("  basis bias A %.4f B %.4f (p_X %.2f; binomial p %s); lag-1 %s; corr(A,B) %.4f"
          % (b["bias_A"], b["bias_B"], b["p_X"], np.round(b["bias_p"], 3), np.round(b["lag1"], 4), b["corr_basis_A_B"]))
    print("  drift chi2 (K=%d chunks/job) Q_Z: %.2f/%d p=%.3f ; Q_X: %.2f/%d p=%.3f" % (K, *b["drift_QZ"], *b["drift_QX"]))
    print("  T12 Supp. Thm 2 key length: %d bits" % b["ell_T12"])
    for lab in ("cka3", "cka4"):
        c = o[lab]
        print("CKA N=%d: M %d, Z rounds %d, X rounds %d, bias %.4f (p_X %.2f, p=%.3f), lag-1 %.4f"
              % (c["N"], c["M"], c["n_Z"], c["m_X"], c["bias"], c["p_X"], c["bias_p"], c["lag1"]))
        print("  Q_X %.4f  Q_AB_i %s ; drift Q_X chi2 %.2f/%d p=%.3f"
              % (c["Q_X"], np.round(c["Q_AB"], 4), *c["drift_QX"]))
        print("  key length: G18 practical projection %d bits ; G18 Thm 3 strict %d bits"
              % (c["ell_practical"], c["ell_G18_strict"]))


if __name__ == "__main__":
    report(analyse(A.load("KEY", sys.argv[1:])))
