"""Executed key post-processing for the randomized-basis runs (X9): error correction,
verification and privacy amplification, applied to the measured per-shot raw keys.

  python postprocess_key.py [KEY_job*.json ...]      (default: all data/second_campaign/KEY_job*.json)

What is executed (all public randomness from numpy, seed recorded):
  1. Sifting      Z-basis rounds form the raw key (BBM92: both parties chose Z; CKA: the shared
                  ancilla chose Z). X rounds estimate the phase error.
  2. Error corr.  Cascade-style interactive correction WITHOUT back-tracking: P passes; each pass
                  permutes the string, splits it into blocks of size k_p (k_1 = ceil(0.73/Q),
                  doubling), compares block parities and runs a binary search (BINARY) on every block
                  with odd parity difference. Every parity bit of Alice's string that is disclosed
                  is counted in `leak_EC`. For N>2 all Bobs share one public permutation and block
                  layout per pass (broadcast), and each distinct parity subset counts once.
                  Passes continue until the verification hash agrees or 12 passes are reached.
  3. Verification Alice and each Bob compare a 2-universal (random Toeplitz) hash of
                  t = ceil(log2((N-1)/eps_cor)) bits.
  4. Key length   BBM92: Tomamichel et al. 2012 Supplementary Theorem 2 with the MEASURED leakage
                  (leak_EC; the T12 formula already charges log2(2/eps_cor) for verification).
                  CKA: Grasselli et al. 2018 Theorem 1 / Eq. (4) with the min-entropy bound of their
                  appendix and the MEASURED leakage (as `ell_G18_practical`, with f n max h(Q) replaced
                  by leak_EC). Cascade is two-way; the bounds are stated for one-way correction, so we
                  charge every disclosed parity bit, which is the standard accounting.
  5. Priv. ampl.  Random Toeplitz hashing of the corrected n-bit string to l bits.
  Success = all parties hold identical final keys (checked directly; only SHA-256 digests saved).
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import glob, hashlib, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.signal import fftconvolve
import _alib as A                     # noqa: F401  (sets path to reanalysis)
import C4_finite_key as F
import analyze_KEY as K
import hw_lib as L

EPS_SEC, EPS_COR = 1e-10, 1e-15
SEED = 20261130
MAX_PASSES = 12


def toeplitz_hash(x, out_len, rng):
    """y = T x over GF(2), T random Toeplitz (out_len x n), via one convolution."""
    n = len(x)
    t = rng.integers(0, 2, n + out_len - 1)
    y = fftconvolve(t.astype(float), x.astype(float))[n - 1:n - 1 + out_len]
    return (np.rint(y).astype(np.int64) % 2).astype(np.int8), t


def toeplitz_apply(x, t, out_len):
    n = len(x)
    y = fftconvolve(t.astype(float), x.astype(float))[n - 1:n - 1 + out_len]
    return (np.rint(y).astype(np.int64) % 2).astype(np.int8)


def cascade_pair(a, b, q_est, rng, verify_bits):
    """Correct b toward a. Returns corrected b, disclosed parities of a, passes used, verified."""
    a = a.astype(np.int8).copy(); b = b.astype(np.int8).copy()
    n = len(a)
    leak = 0
    k = max(4, int(math.ceil(0.73 / max(q_est, 1e-4))))
    passes = 0
    verified = False
    while passes < MAX_PASSES:
        passes += 1
        perm = rng.permutation(n)
        pa, pb = a[perm], b[perm]
        for s in range(0, n, k):
            e = min(s + k, n)
            leak += 1                                   # block parity of a disclosed
            if (pa[s:e].sum() - pb[s:e].sum()) % 2 == 0:
                continue
            lo, hi = s, e                               # BINARY: find one error
            while hi - lo > 1:
                mid = (lo + hi) // 2
                leak += 1
                if (pa[lo:mid].sum() - pb[lo:mid].sum()) % 2 == 1:
                    hi = mid
                else:
                    lo = mid
            pb[lo] ^= 1
        b[perm] = pb
        k = min(2 * k, n)
        # verification after each pass from pass 4 on (hash bits are counted separately)
        if passes >= 4:
            ha, t = toeplitz_hash(a, verify_bits, rng)
            hb = toeplitz_apply(b, t, verify_bits)
            if np.array_equal(ha, hb):
                verified = True
                break
    return b, leak, passes, verified


def cascade_multi(alice, bobs, q_est, rng, verify_bits):
    """Broadcast version for N parties: every pass uses ONE public permutation and block size for
    all Bobs, so a block parity of Alice's string is disclosed once to everyone. Binary-search
    parities are subsets of Alice's string; identical subsets disclosed to several Bobs are counted
    once. leak = number of distinct parity subsets of Alice's string that are disclosed."""
    a = alice.astype(np.int8)
    n = len(a)
    bs = [b.astype(np.int8).copy() for b in bobs]
    done = [False] * len(bs)
    disclosed = set()
    k = max(4, int(math.ceil(0.73 / max(q_est, 1e-4))))
    passes = 0
    while passes < MAX_PASSES and not all(done):
        passes += 1
        perm = rng.permutation(n)
        pa = a[perm]
        pbs = [b[perm] for b in bs]
        for s in range(0, n, k):
            e = min(s + k, n)
            disclosed.add((passes, s, e))
            for i, pb in enumerate(pbs):
                if done[i] or (pa[s:e].sum() - pb[s:e].sum()) % 2 == 0:
                    continue
                lo, hi = s, e
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    disclosed.add((passes, lo, mid))
                    if (pa[lo:mid].sum() - pb[lo:mid].sum()) % 2 == 1:
                        hi = mid
                    else:
                        lo = mid
                pb[lo] ^= 1
        for i, pb in enumerate(pbs):
            bs[i][perm] = pb
        k = min(2 * k, n)
        if passes >= 4:
            ha, t = toeplitz_hash(a, verify_bits, rng)
            for i in range(len(bs)):
                if not done[i]:
                    done[i] = bool(np.array_equal(ha, toeplitz_apply(bs[i], t, verify_bits)))
    return bs, len(disclosed), passes, done


def ell_G18_executed(N, n, mx, QX, leak, eps_tot, eps_EC):
    best = (-1e99, None)
    rest = eps_tot - eps_EC
    for ePE in F.eps_grid(rest / 2):
        ePA = rest - 2 * ePE
        if ePA <= 0:
            continue
        dX = 2 * F.xi(ePE ** 2, n, mx)
        v = n * (1 - F.h(QX + dX)) - leak - math.log2(2 * (N - 1) / eps_EC) - 2 * math.log2(1 / (2 * ePA))
        if v > best[0]:
            best = (v, dict(eps_PE=ePE, eps_PA=ePA, dX=dX))
    return math.floor(best[0]), best[1]


def run(jobs, cid, rng):
    B, Kk, jid, p = K.stream(jobs, cid)
    if cid == "KEY_bbm92":
        N = 2
        za = (B[:, 0] == 0) & (B[:, 1] == 0)
        xx = (B[:, 0] == 1) & (B[:, 1] == 1)
        raw = Kk[za][:, :2]
        k_test = int(xx.sum())
        QX = float((Kk[xx, 0] != Kk[xx, 1]).mean())
    else:
        N = p["N"]
        z = B[:, 0] == 0
        x = ~z
        raw = Kk[z][:, :N]
        k_test = int(x.sum())
        QX = float((Kk[x].sum(axis=1) % 2 == 1).mean())
    n = len(raw)
    alice = raw[:, 0]
    q_before = [float((alice != raw[:, i]).mean()) for i in range(1, N)]
    t_bits = int(math.ceil(math.log2((N - 1) / EPS_COR)))
    if N == 2:
        b1, leak, p1, v1 = cascade_pair(alice, raw[:, 1], q_before[0], rng, t_bits)
        corrected, passes, ver = [b1], [p1], [v1]
    else:
        corrected, leak, p, ver = cascade_multi(alice, [raw[:, i] for i in range(1, N)],
                                                max(q_before), rng, t_bits)
        passes = [p]
    resid = [int((alice != bi).sum()) for bi in corrected]
    if N == 2:
        ell, _ = F.ell_T12_thm(n, k_test, QX, leak, EPS_SEC, EPS_COR)
    else:
        ell, _ = ell_G18_executed(N, n, k_test, QX, leak, EPS_SEC + EPS_COR, EPS_COR)
    out = {"circuit": cid, "N": N, "jobs": [d["job"].get("job_id") for d in jobs],
           "n_raw_key": n, "k_test": k_test, "Q_X": QX, "Q_AB_before": q_before,
           "t_verify_bits": t_bits, "passes": passes, "verified": ver, "leak_EC_bits": leak,
           "leak_per_bit": leak / n, "f_equiv": leak / (n * max(F.h(max(q_before)), 1e-12)),
           "residual_errors_after_EC": resid, "ell": int(ell)}
    if ell > 0 and all(ver):
        ka, t = toeplitz_hash(alice, ell, rng)
        keys = [ka] + [toeplitz_apply(bi, t, ell) for bi in corrected]
        out["final_keys_identical"] = all(np.array_equal(ka, kb) for kb in keys[1:])
        out["final_key_sha256"] = hashlib.sha256(np.packbits(ka).tobytes()).hexdigest()
        out["final_key_bias"] = float(ka.mean())
    else:
        out["final_keys_identical"] = None
    return out


def main(argv):
    files = argv or sorted(glob.glob(os.path.join(L.DATA, "KEY_job*.json")))
    jobs = [json.load(open(f)) for f in files]
    rng = np.random.default_rng(SEED)
    res = {"files": [os.path.basename(f) for f in files], "seed": SEED,
           "eps_sec": EPS_SEC, "eps_cor": EPS_COR, "results": []}
    for cid in ("KEY_bbm92", "KEY_cka3", "KEY_cka4"):
        try:
            o = run(jobs, cid, rng)
        except (IndexError, KeyError) as e:
            print(cid, "missing:", e); continue
        res["results"].append(o)
        print("%-9s n=%6d  Q_X=%.4f  Q_AB=%s  leak=%6d (%.3f/bit, f~%.2f)  passes=%s  verified=%s  "
              "residual=%s  l=%6d  identical=%s"
              % (cid, o["n_raw_key"], o["Q_X"], [round(q, 4) for q in o["Q_AB_before"]], o["leak_EC_bits"],
                 o["leak_per_bit"], o["f_equiv"], o["passes"], o["verified"], o["residual_errors_after_EC"],
                 o["ell"], o["final_keys_identical"]))
    L.save_json_path(os.path.join(paths.out("second_campaign"), "KEY_postprocessing.json"), res)


if __name__ == "__main__":
    main(sys.argv[1:])
